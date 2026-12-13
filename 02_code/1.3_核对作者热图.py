# ==================== 可修改区域 ====================
# 输入为 1.2 生成的结果目录，内含 attention.npz。可用项目相对路径或绝对路径。
RESULT_DIR = "03_report/首词注意力"
# 选择要对照的层。保留 1、7、21、28 中的一项或多项，对应作者公开图的四个面板。
LAYERS = [1, 7, 21, 28]

# ==================== 说明区域：无需修改 ====================
# 在 VS Code 中运行。首次运行从作者的公开模型仓库获取每个模型的示例 PNG。
# 对比热图每格中心像素的 RGB 三个颜色值，输出 demo_comparison.csv。
# 色图会将连续数值分级，同色仅表示落入相同色阶，无法确定浮点值完全相同。
# 该核对仅适用于作者的 8 词元原句及所列版本的 1400 × 1200 原图。

# ==================== 程序实现：无需修改 ====================
import csv
import subprocess
from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REVISION = "aad415c45ec6b4fa727ef3ff3f4e9f62f958d49b"
# 原图的四个热图左上角像素坐标，单位为像素，横坐标在前。
PANELS = {1: (111, 30), 7: (793, 30), 21: (111, 623), 28: (793, 623)}


def reference_image(model):
    filename = f"{model}_selected_layer_attention_maps.png"
    path = ROOT / ".cache" / filename
    if not path.is_file():
        path.parent.mkdir(exist_ok=True)
        url = f"https://huggingface.co/QwQZh/gated_attention/resolve/{REVISION}/{filename}"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(path) + ".part", url], check=True)
        Path(str(path) + ".part").replace(path)
    with Image.open(path) as image:
        if image.size != (1400, 1200):
            raise ValueError(f"原图尺寸已变化，需重新定位热图区域。文件为 {path}")
        return np.array(image.convert("RGB"))


def main():
    if not LAYERS or not set(LAYERS) <= PANELS.keys() or len(LAYERS) != len(set(LAYERS)):
        raise ValueError("LAYERS 请从 1、7、21、28 中选取互不重复的层。")
    output = ROOT / RESULT_DIR
    with np.load(output / "attention.npz") as data:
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
