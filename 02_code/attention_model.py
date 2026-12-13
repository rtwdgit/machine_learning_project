"""用作者公开的 28 层 Qwen3 权重逐层计算首词注意力。

对应 QwQZh/gated_attention 的 modeling_qwen3.py 中的 Qwen3DecoderLayer
和 Qwen3Attention。按层读取权重，在 CPU 上用 FP32 计算，省去词表预测。
"""

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F


def rotary_tables(length, head_dim, theta):
    frequencies = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(length).float(), frequencies)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


def rms_norm(x, scale, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * scale


def decoder_layer(hidden, weights, config, cos, sin, mask):
    batch, length, width = hidden.shape
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = width // heads
    group = heads // kv_heads
    eps = config["rms_norm_eps"]

    x = rms_norm(hidden, weights["input_layernorm.weight"], eps)
    queries = F.linear(x, weights["self_attn.q_proj.weight"])
    keys = F.linear(x, weights["self_attn.k_proj.weight"])
    values = F.linear(x, weights["self_attn.v_proj.weight"])

    # 作者将每个 KV 组的查询和门控参数相邻存储，必须先分组再拆分。
    gated = config["headwise_attn_output_gate"] or config["elementwise_attn_output_gate"]
    if gated:
        gate_dim = 1 if config["headwise_attn_output_gate"] else head_dim
        packed = queries.view(batch, length, kv_heads, -1)
        queries, gate = packed.split([group * head_dim, group * gate_dim], dim=-1)
        gate = gate.reshape(batch, length, heads, gate_dim)

    queries = queries.reshape(batch, length, heads, head_dim).transpose(1, 2)
    keys = keys.view(batch, length, kv_heads, head_dim).transpose(1, 2)
    values = values.view(batch, length, kv_heads, head_dim).transpose(1, 2)
    queries = rms_norm(queries, weights["self_attn.q_norm.weight"], eps)
    keys = rms_norm(keys, weights["self_attn.k_norm.weight"], eps)
    queries = rotate(queries, cos, sin)
    keys = rotate(keys, cos, sin).repeat_interleave(group, dim=1)
    values = values.repeat_interleave(group, dim=1)

    logits = queries @ keys.transpose(-1, -2) / math.sqrt(head_dim)
    attention = (logits + mask).softmax(dim=-1)
    output = (attention @ values).transpose(1, 2)
    if gated:
        output = output * gate.sigmoid()
    hidden = hidden + F.linear(output.reshape(batch, length, width), weights["self_attn.o_proj.weight"])

    x = rms_norm(hidden, weights["post_attention_layernorm.weight"], eps)
    features = F.silu(F.linear(x, weights["mlp.gate_proj.weight"]))
    features *= F.linear(x, weights["mlp.up_proj.weight"])
    hidden = hidden + F.linear(features, weights["mlp.down_proj.weight"])
    return hidden, attention


@torch.inference_mode()
def measure(model_dir: Path, samples, demo_ids, batch_size):
    """对所有样本按层前向传播。第 0 行为示例句，其余行为等长的真实段落。"""
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu",
                       weights_only=True, mmap=True)
    length = len(samples[0])
    demo_length = len(demo_ids)
    # 右侧补齐的位置位于未来，因果掩码使它们不影响原句的任一位置。
    padded_demo = demo_ids + [0] * (length - demo_length)
    ids = torch.tensor([padded_demo, *samples])
    hidden = F.embedding(ids, state["model.embed_tokens.weight"]).float()
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    cos, sin = rotary_tables(length, head_dim, config["rope_theta"])
    mask = torch.full((length, length), -torch.inf).triu(1)
    first_column = torch.empty(len(samples), config["num_hidden_layers"], length)
    maps = []
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        weights = {key[len(prefix):]: value.float() for key, value in state.items()
                   if key.startswith(prefix)}
        for start in range(0, len(ids), batch_size):
            stop = min(start + batch_size, len(ids))
            hidden[start:stop], attention = decoder_layer(
                hidden[start:stop], weights, config, cos, sin, mask
            )
            if start == 0 and layer in (0, 6, 20, 27):
                maps.append(attention[0, :, :demo_length, :demo_length].mean(dim=0))
            # 第一列是各查询位置分给首词元的注意力，先对头取平均。
            first = max(start, 1)
            first_column[first - 1:stop - 1, layer] = attention[first - start:, :, :, 0].mean(dim=1)
        del weights
        if (layer + 1) % 7 == 0:
            print(f"{model_dir.name}  第 {layer + 1} 层完成", flush=True)
    return first_column.numpy(), torch.stack(maps).numpy()
