"""逐层测量首词元注意力，输出按层、按段统计与示例热图。"""

import argparse
import csv
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import ROOT
from gated_attention.attention_model import measure
from gated_attention.plot_attention import plot_results

INPUT_FILE = "results/attention/inputs.json"
SAMPLE_NUMBERS = []
BATCH_SIZE = 8
CPU_THREADS = 8
MODEL_DIR = ".cache"
RESULT_DIR = "results/attention"


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_results(output, manifest, numbers, columns, maps):
    models = manifest["models"]
    # columns 的四个维度为模型、段落、模型层、发起查询的位置。
    scores = columns[:, :, :, 1:].mean(axis=-1, dtype=np.float64)
    inclusive = columns.mean(axis=-1, dtype=np.float64)
    by_passage = scores.mean(axis=2)
    np.savez_compressed(output / "attention.npz", models=models, tokens=manifest["demo_tokens"],
                        demo=maps, first_column=columns, scores=scores, sample_numbers=numbers)
    layers, passages, summary = [], [], []
    for index, name in enumerate(models):
        stats = {"model": name, "passages": len(numbers), "tokens": manifest["token_count"],
                 "excluding_self": scores[index].mean(), "including_self": inclusive[index].mean()}
        if "baseline" in models:
            changes = by_passage[index] - by_passage[models.index("baseline")]
            stats.update(change_pp=100 * changes.mean(), lower=int((changes < 0).sum()),
                         equal=int((changes == 0).sum()), higher=int((changes > 0).sum()))
        summary.append(stats)
        for layer, average in enumerate(scores[index].mean(axis=0), start=1):
            layers.append({"model": name, "layer": layer, "excluding_self": average,
                           "including_self": inclusive[index, :, layer - 1].mean()})
        for pos, number in enumerate(numbers):
            sample = manifest["samples"][number - 1]
            row = {"model": name, "sample": number, "title": sample["title"],
                   "paragraph": sample["paragraph"], "excluding_self": by_passage[index, pos],
                   "including_self": inclusive[index, pos].mean()}
            if "baseline" in models:
                row["change_pp"] = 100 * changes[pos]
            passages.append(row)
        print(f"{name}  排除首行 {stats['excluding_self']:.4%}，包含首行 {stats['including_self']:.4%}")
    save_csv(output / "summary.csv", summary)
    save_csv(output / "by_layer.csv", layers)
    save_csv(output / "by_passage.csv", passages)
    plot_results(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=INPUT_FILE, help="模型与输入词元清单")
    parser.add_argument("--output-dir", type=Path, default=RESULT_DIR, help="结果保存目录")
    parser.add_argument("--samples", type=int, nargs="+", default=SAMPLE_NUMBERS, help="从 1 开始的段落序号")
    args = parser.parse_args()
    manifest = json.loads((ROOT / args.input_file).read_text(encoding="utf-8"))
    sample_count = len(manifest["samples"])
    numbers = args.samples or list(range(1, sample_count + 1))
    if len(set(numbers)) != len(numbers) or not all(1 <= i <= sample_count for i in numbers):
        raise ValueError(f"SAMPLE_NUMBERS 须为 1～{sample_count} 之间互不重复的段落序号。")
    if BATCH_SIZE < 1 or CPU_THREADS < 1:
        raise ValueError("BATCH_SIZE 和 CPU_THREADS 均须为正整数。")
    torch.set_num_threads(CPU_THREADS)
    samples = [manifest["samples"][i - 1]["ids"] for i in numbers]
    columns, maps = [], []
    for name in manifest["models"]:
        folder = ROOT / MODEL_DIR / f"1B_{name}"
        if not (folder / "pytorch_model.bin").is_file():
            raise FileNotFoundError(f"缺少 {folder / 'pytorch_model.bin'}，请核对 MODEL_DIR 或在数据准备时开启 DOWNLOAD_WEIGHTS。")
        start = perf_counter()
        first_column, demo = measure(folder, samples, manifest["demo_ids"], BATCH_SIZE)
        columns.append(first_column)
        maps.append(demo)
        print(f"{name} 用时 {perf_counter() - start:.1f} 秒", flush=True)

    output = ROOT / args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    save_results(output, manifest, numbers, np.stack(columns), np.stack(maps))
    print(f"结果已保存至 {output}")


if __name__ == "__main__":
    main()
