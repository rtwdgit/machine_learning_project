"""将 8 词元示例的热图中心颜色与作者原图逐格对照。"""

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import MODEL_URL, ROOT

RESULT_DIR = "results/attention"
LAYERS = [1, 7, 21, 28]
# 原图的四个热图左上角像素坐标，单位为像素，横坐标在前。
PANELS = {1: (111, 30), 7: (793, 30), 21: (111, 623), 28: (793, 623)}


def reference_image(model):
    filename = f"{model}_selected_layer_attention_maps.png"
    path = ROOT / ".cache" / filename
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        url = f"{MODEL_URL}/{filename}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(path) + ".part", url], check=True)
        Path(str(path) + ".part").replace(path)
    with Image.open(path) as image:
        if image.size != (1400, 1200):
            raise ValueError(f"原图尺寸已变化，需重新定位热图区域。文件为 {path}")
        return np.array(image.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR, help="含 attention.npz 的目录")
    parser.add_argument("--output-dir", type=Path, help="CSV 输出目录，默认与输入相同")
    args = parser.parse_args()
    if not LAYERS or not set(LAYERS) <= PANELS.keys() or len(LAYERS) != len(set(LAYERS)):
        raise ValueError("LAYERS 请从 1、7、21、28 中选取互不重复的层。")
    source = ROOT / args.result_dir
    output = ROOT / args.output_dir if args.output_dir else source
    output.mkdir(exist_ok=True, parents=True)
    with np.load(source / "attention.npz") as data:
        models, maps = data["models"], data["demo"]
        if "".join(data["tokens"]).replace("Ġ", " ") != "Sparse gating mechanism mitigates attention sink.":
            raise ValueError("输入句子与作者示例不同，请核对 RESULT_DIR 和 inputs.json。")
    rows = []
    centers = (np.arange(8) + 0.5) * (474 / 8)
    for model, demo in zip(models, maps):
        reference = reference_image(model)
        for layer in LAYERS:
            x, y = PANELS[layer]
            original = reference[np.ix_((centers + y).astype(int), (centers + x).astype(int))]
            calculated = mpl.colormaps["viridis"](demo[list(PANELS).index(layer)], bytes=True)[..., :3]
            delta = np.abs(original.astype(int) - calculated.astype(int))
            matches = int(np.all(delta == 0, axis=2).sum())
            rows.append([model, layer, matches, 64, delta.max()])
            print(f"{model} 第 {layer} 层同色格数 {matches}/64，最大颜色通道差 {delta.max()}")
    with (output / "demo_comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "layer", "matching_cells", "all_cells", "max_channel_difference"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
