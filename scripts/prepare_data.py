"""准备 SQuAD 开发集、输入清单与固定版本的作者权重。"""

import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import MODEL_URL, ROOT, MODELS as AVAILABLE

SAMPLE_COUNT = 60
TOKEN_COUNT = 64
RANDOM_SEED = 2025
ARTICLES = []
DOWNLOAD_WEIGHTS = True
MODELS = list(AVAILABLE)
CACHE = ROOT / ".cache"
OUTPUT = ROOT / "results/attention"
DATA_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"
DEMO = "Sparse gating mechanism mitigates attention sink."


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-weights", action="store_true", help="仅准备数据、分词器与模型配置")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="输入清单保存目录")
    args = parser.parse_args()
    output = ROOT / args.output_dir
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
    output.mkdir(parents=True, exist_ok=True)
    (output / "inputs.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"选出 {len(samples)} 段，来自 {len({s['title'] for s in samples})} 篇文章，每段 {TOKEN_COUNT} 个词元。")
    for name in MODELS:
        folder = f"1B_{name}"
        fetch(f"{MODEL_URL}/{folder}/config.json", CACHE / folder / "config.json")
        if DOWNLOAD_WEIGHTS and not args.no_weights:
            fetch(f"{MODEL_URL}/{folder}/pytorch_model.bin", CACHE / folder / "pytorch_model.bin")


if __name__ == "__main__":
    main()
