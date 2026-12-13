# ==================== 可修改区域 ====================
RUN_MODELS = ["baseline", "gate_headwise", "gate_elementwise"]
SAMPLE_NUMBERS = []  # [] 使用全部，或指定题号，如 [1, 2]。子集测试请另设输出目录。
CPU_THREADS = 8
INPUT_DIR = ".cache"
QUESTION_FILE = "02_code/evidence/questions.json"
OUTPUT_DIR = "03_report/证据定位"

# ==================== 说明区域：无需修改 ====================
# 三种顺序同时前向传播。每个模型逐层计算，用最后位置预测空格加单个字母。
# 同时提取提问时、提问前的注意力和首列均值。每个模型完成后写出原始分数。
# 编辑 RUN_MODELS 即可单独补跑某个模型，默认结果目录中不要混用不同题单。
# ==================== 程序实现：无需修改 ====================
import json
import math
from time import perf_counter

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from attention_model import decoder_layer, rms_norm, rotary_tables
from evidence_data import MODELS, ROOT, build_prompt, dataset, read_question, write_csv


@torch.inference_mode()
def run(model, tasks, label_ids):
    start = perf_counter()
    folder = ROOT / INPUT_DIR / ("1B_" + model)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    state = torch.load(folder / "pytorch_model.bin", weights_only=True, mmap=True, map_location="cpu")
    hidden = [F.embedding(torch.tensor(t["inputs"]), state["model.embed_tokens.weight"]).float()
              for _, _, t in tasks]
    maximum = max(h.size(1) for h in hidden)
    cos, sin = rotary_tables(maximum, config["hidden_size"] // config["num_attention_heads"],
                             config["rope_theta"])
    mask = torch.full((maximum, maximum), -torch.inf).triu(1)
    layers = config["num_hidden_layers"]
    # 第一行保存提问前的标题注意力，第二行保存问题文本注意力，各自先在头和查询位置上取均值。
    profiles = [torch.zeros(2, 3, h.size(1), dtype=torch.float64) for h in hidden]
    sinks = torch.zeros(len(tasks), 3, dtype=torch.float64)
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        weights = {k[len(prefix):]: v.float() for k, v in state.items() if k.startswith(prefix)}
        for i, (_, _, task) in enumerate(tasks):
            n = hidden[i].size(1)
            hidden[i], attn = decoder_layer(hidden[i], weights, config, cos[:n], sin[:n], mask[:n, :n])
            q0, q1 = task["q0"], task["q1"]
            profiles[i][0] += attn[:, :, task["ref"]:q0].mean((1, 2))
            profiles[i][1] += attn[:, :, q0:q1].mean((1, 2))
            sinks[i] += attn[:, :, 1:, 0].mean((1, 2))
            del attn
        del weights
        print(f"{model}  第 {layer + 1}/{layers} 层  累计 {perf_counter()-start:.1f} 秒", flush=True)

    head = state["lm_head.weight"][label_ids].float()
    scale = state["model.norm.weight"].float()
    rows = []
    for i, (number, entry, task) in enumerate(tasks):
        final = rms_norm(hidden[i][:, -1], scale, config["rms_norm_eps"])
        logits = F.linear(final, head)
        for r, order in enumerate(task["orders"]):
            for pos, paragraph in enumerate(order):
                label = entry["labels"][pos]
                lo, hi = task["spans"][r][pos]
                reference, density = (profiles[i][:, r, lo:hi].mean(-1) / layers).tolist()
                logit = logits[r, "ABC".index(label)].item()
                if not (0 < density <= 1 and 0 < reference <= 1 and math.isfinite(logit)):
                    raise ArithmeticError(f"发现异常分数 {model} 题号 {number}")
                rows.append(dict(model=model, sample=number, id=entry["id"], title=entry["title"],
                                 rotation=r, position=pos+1, label=label, paragraph=paragraph,
                                 gold=entry["gold"], tokens=hidden[i].size(1), span_tokens=hi-lo,
                                 logit=logit, density=density, reference=reference,
                                 lift=math.log(density/reference), sink=sinks[i, r].item()/layers,
                                 input_sha256=task["fingerprint"]))
    write_csv(ROOT / OUTPUT_DIR / "raw" / (model + ".csv"), rows)
    print(f"{model} 已保存 {len(rows)} 条候选记录，用时 {perf_counter()-start:.1f} 秒", flush=True)


def main():
    torch.set_num_threads(CPU_THREADS)
    src = ROOT / INPUT_DIR
    tokenizer = Tokenizer.from_file(str(src / "tokenizer.json"))
    articles = dataset(src)
    entries = json.loads((ROOT / QUESTION_FILE).read_text(encoding="utf-8"))["questions"]
    numbers = SAMPLE_NUMBERS or list(range(1, len(entries)+1))
    if not RUN_MODELS or set(RUN_MODELS) - set(MODELS) or len(set(RUN_MODELS)) != len(RUN_MODELS):
        raise ValueError("请检查 RUN_MODELS 的模型名称或重复项。")
    if len(set(numbers)) != len(numbers) or min(numbers) < 1 or max(numbers) > len(entries):
        raise ValueError("请检查题号范围或重复项。")
    choices = [tokenizer.encode(" " + c, add_special_tokens=False).ids for c in "ABC"]
    if any(len(c) != 1 for c in choices) or len({c[0] for c in choices}) != 3:
        raise ValueError("标签必须为三个独立的单词元。")
    tasks = []
    for number in numbers:
        entry = entries[number-1]
        question, _, texts = read_question(articles, entry)
        tasks.append((number, entry, build_prompt(tokenizer, question, texts, entry["labels"])))
    lengths = [len(t["inputs"][0]) for _, _, t in tasks]
    print(f"每模型 {len(tasks)*3} 次输入，长度 {min(lengths)}～{max(lengths)}，合计 {sum(lengths)*3} 词元", flush=True)
    for model in RUN_MODELS:
        run(model, tasks, [c[0] for c in choices])


if __name__ == "__main__":
    main()
