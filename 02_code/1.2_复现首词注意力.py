# ==================== 可修改区域 ====================
# 输入清单包含作者示例句、SQuAD 段落和参与对照的模型。可改为另一份同格式 JSON。
INPUT_FILE = "03_report/首词注意力/inputs.json"
# 样本按清单从 1 起编号。[] 使用全部，或填如 [1, 5, 9]，每项在清单范围内且互不重复。
SAMPLE_NUMBERS = []
# 每批使用几个输入序列，正整数，如 4、8、16。内存有限时可减小。
BATCH_SIZE = 8
# CPU 计算线程数，正整数，如 4 或 8，建议不超过本机逻辑处理器数。
CPU_THREADS = 8
# 权重目录和结果目录支持绝对路径，或相对于项目根目录的路径。
MODEL_DIR = ".cache"
RESULT_DIR = "03_report/首词注意力"

# ==================== 说明区域：无需修改 ====================
# 在 VS Code 运行。输入清单及权重由 1.1_准备复现数据.py 获取。
# 取每段第 2 个至最后一个位置分给首词元的注意力，对各头、位置和层取平均。
# 首个位置只能看到自身，其权重为 1。另存包含首行时的统计值供对照。
# 结果包含总体统计、逐层和逐段明细、四层示例图、注意力逐层曲线及配对差值图。
# 修改输入或选取子集时，使用不同的 RESULT_DIR 可保留之前的结果。

# ==================== 程序实现：无需修改 ====================
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from attention_model import measure
from plot_attention import plot_results


ROOT = Path(__file__).resolve().parents[1]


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
    manifest = json.loads((ROOT / INPUT_FILE).read_text(encoding="utf-8"))
    sample_count = len(manifest["samples"])
    numbers = SAMPLE_NUMBERS or list(range(1, sample_count + 1))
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

    output = ROOT / RESULT_DIR
    output.mkdir(parents=True, exist_ok=True)
    save_results(output, manifest, numbers, np.stack(columns), np.stack(maps))
    print(f"结果已保存至 {output}")


if __name__ == "__main__":
    main()
