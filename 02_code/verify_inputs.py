# ==================== 可修改区域 ====================
CACHE_DIR = ".cache"  # 1.1 下载的目录
CHECK_MODELS = True   # 只检查题库和分词器时设为 False
CHECK_IMAGES = True   # 未执行 1.3 时设为 False

# ==================== 说明区域：无需修改 ====================
# 独立核对本次推理使用的文件，不访问网络或加载模型。文件缺失或内容不符则报错。
# 三个权重的 SHA-256 来自作者仓库固定版本的 LFS 对象编号，已与本地实测值比对。
# 其余摘要对应本次复现用的本地副本。固定版本中的三个 tokenizer.json 相同。
# https://huggingface.co/api/models/QwQZh/gated_attention/tree/aad415c45ec6b4fa727ef3ff3f4e9f62f958d49b?recursive=true
# ==================== 程序实现：无需修改 ====================
import hashlib
from pathlib import Path

SHA256 = {
    "1B_baseline/config.json": "f990469a9f395002190ad277b6b759d6650988b4df9b9eeeb590d1df13b2ab85",
    "1B_baseline/pytorch_model.bin": "db6bba7e1e51674c34691a7daceb7c69fcc6b1145c74ecc85d5fc6e495cff970",
    "1B_gate_elementwise/config.json": "6721313117e545f38ba73a5023fb6393e653db7ba24d4b6a13a5b93fdfbf090e",
    "1B_gate_elementwise/pytorch_model.bin": "284bcb0e64b42027fe6fa13f513a1a5659370d4f681a009a53c32d9b20121e79",
    "1B_gate_headwise/config.json": "b6c9c76d40c4af97faefba846f0c03e5412aac7a84e244cd3017b747985271ea",
    "1B_gate_headwise/pytorch_model.bin": "b2fb9c53e4d92b8e83dcc82bd243f62c584f691c7afcd857572b335723619f8a",
    "baseline_selected_layer_attention_maps.png": "d5c715763023390dd838a277fea5f70746e49e599ca02902b4b5171001f8aa0c",
    "dev-v1.1.json": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9",
    "gate_elementwise_selected_layer_attention_maps.png": "5eff1a578335c220b805a7fcebd960613515e3107b9f817eeb9125d941047652",
    "gate_headwise_selected_layer_attention_maps.png": "d1fe5a1aa8ed53bcddd4aebc9227f3eefa939938bf753eceb22ff800d4318f27",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
}


def main():
    root = Path(__file__).resolve().parents[1] / CACHE_DIR
    failures = []
    for name, reference in SHA256.items():
        if name.startswith("1B_") and not CHECK_MODELS:
            continue
        if name.endswith(".png") and not CHECK_IMAGES:
            continue
        if not (root/name).is_file():
            failures.append(f"缺少 {name}")
            continue
        digest = hashlib.sha256()
        with (root/name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024*1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != reference:
            failures.append(f"摘要不匹配 {name}")
        else:
            print("通过", name, flush=True)
    if failures:
        raise ValueError("\n".join(failures))


if __name__ == "__main__":
    main()
