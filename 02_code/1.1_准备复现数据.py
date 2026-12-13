# ==================== 可修改区域 ====================
# 输入为 SQuAD 1.1 开发集。每篇文章轮流选一段，直到满足数量。
SAMPLE_COUNT = 60       # 段落数，设为正整数，如 12 或 60。上限为符合长度的不同段落数。
TOKEN_COUNT = 64        # 每段保留开头多少个词元，可选 8～32768，实际需有足够长的段落。
RANDOM_SEED = 2025      # 随机打乱文章和段落的整数种子，固定时选取结果可重复。
ARTICLES = []           # 空列表使用全部文章，或填原文标题，如 ["Super_Bowl_50"]。
DOWNLOAD_WEIGHTS = True  # True 下载所选权重（三套共约 10.34 GB），False 仅准备输入与配置。
MODELS = ["baseline", "gate_headwise", "gate_elementwise"]  # 保留要测的模型名，每个至多一次。

# ==================== 说明区域：无需修改 ====================
# 在 VS Code 中运行此文件。首次下载使用网络，文件保存在项目 .cache 目录。
# baseline 无门控，gate_headwise 逐头门控，gate_elementwise 逐元素门控。
# 三个模型的权重合计约 10.34 GB。已完整下载的文件会复用，中断后再次运行可续传。
# 输入段落序号从 1 开始，按原文章内的顺序计算。清单含文章名、段落序号和实际词元。
# 结果目录 03_report/首词注意力/inputs.json 同时用于三种模型。

# ==================== 程序实现：无需修改 ====================
import json
import random
import subprocess
from pathlib import Path

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
OUTPUT = ROOT / "03_report" / "首词注意力"
REVISION = "aad415c45ec6b4fa727ef3ff3f4e9f62f958d49b"
MODEL_URL = f"https://huggingface.co/QwQZh/gated_attention/resolve/{REVISION}"
DATA_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
DEMO = "Sparse gating mechanism mitigates attention sink."
AVAILABLE = ("baseline", "gate_headwise", "gate_elementwise")


def fetch(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    print(f"下载 {path.relative_to(ROOT)}", flush=True)
    subprocess.run(["curl", "-fLSs", "--retry", "3", "--connect-timeout", "20",
                    "-C", "-", "-o", str(temporary), url], check=True)
    temporary.replace(path)


def select_samples(articles, tokenizer):
    rng = random.Random(RANDOM_SEED)
    unknown = set(ARTICLES) - {article["title"] for article in articles}
    if unknown:
        raise ValueError(f"ARTICLES 中未找到原文标题 {sorted(unknown)}，请使用数据集的 title。")
    groups = []
    seen = set()
    for article in articles:
        title = article["title"]
        if ARTICLES and title not in ARTICLES:
            continue
        candidates = []
        for index, paragraph in enumerate(article["paragraphs"], start=1):
            text = paragraph["context"]
            if text in seen:
                continue
            seen.add(text)
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if len(ids) >= TOKEN_COUNT:
                candidates.append({"title": title, "paragraph": index,
                                   "question_id": paragraph["qas"][0]["id"],
                                   "ids": ids[:TOKEN_COUNT]})
        rng.shuffle(candidates)
        if candidates:
            groups.append(candidates)

    total = sum(map(len, groups))
    if not 1 <= SAMPLE_COUNT <= total:
        raise ValueError(f"当前 ARTICLES 和 TOKEN_COUNT 下可用 {total} 段，请调整 SAMPLE_COUNT 或筛选条件。")
    rng.shuffle(groups)
    samples = []
    while len(samples) < SAMPLE_COUNT:
        for group in groups:
            if group:
                samples.append(group.pop())
            if len(samples) == SAMPLE_COUNT:
                break
    return samples


def main():
    if not MODELS or len(set(MODELS)) != len(MODELS) or not set(MODELS) <= set(AVAILABLE):
        raise ValueError(f"MODELS 请从 {AVAILABLE} 中选取一个或多个不同的模型名。")
    if not 8 <= TOKEN_COUNT <= 32768:
        raise ValueError("TOKEN_COUNT 应在 8～32768 之间。")
    fetch(DATA_URL, CACHE / "dev-v1.1.json")
    fetch(f"{MODEL_URL}/1B_baseline/tokenizer.json", CACHE / "tokenizer.json")
    tokenizer = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
    demo = tokenizer.encode(DEMO, add_special_tokens=False)
    articles = json.loads((CACHE / "dev-v1.1.json").read_text(encoding="utf-8"))["data"]
    samples = select_samples(articles, tokenizer)
    manifest = {
        "dataset": DATA_URL, "model_url": MODEL_URL, "models": MODELS,
        "seed": RANDOM_SEED, "token_count": TOKEN_COUNT, "demo": DEMO,
        "demo_ids": demo.ids, "demo_tokens": demo.tokens, "samples": samples,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "inputs.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"选出 {len(samples)} 段，来自 {len({s['title'] for s in samples})} 篇文章，每段 {TOKEN_COUNT} 个词元。")
    for name in MODELS:
        folder = f"1B_{name}"
        fetch(f"{MODEL_URL}/{folder}/config.json", CACHE / folder / "config.json")
        if DOWNLOAD_WEIGHTS:
            fetch(f"{MODEL_URL}/{folder}/pytorch_model.bin", CACHE / folder / "pytorch_model.bin")


if __name__ == "__main__":
    main()
