"""从 attention.npz 绘制示例注意力、逐层均值和同段配对差值。"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


LABELS = {
    "baseline": "无门控",
    "gate_headwise": "逐头门控",
    "gate_elementwise": "逐元素门控",
}
COLORS = {
    "baseline": "#34445C",
    "gate_headwise": "#C45A17",
    "gate_elementwise": "#007975",
}
MARKERS = {"baseline": "o", "gate_headwise": "^", "gate_elementwise": "s"}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.unicode_minus": False,
    "axes.labelcolor": "#263951",
    "text.color": "#192E46",
    "savefig.dpi": 240,
}


def _plot_demo(output, models, tokens, demo):
    labels = [token.replace("Ġ", " ").strip() or "空格" for token in tokens]
    fig = Figure(figsize=(14, 3.2 * len(models) + 1.3), layout="constrained")
    axes = fig.subplots(len(models), 4, sharex=True, sharey=True, squeeze=False)
    fig.suptitle("作者示例句中各词元的注意力权重（各注意力头取平均）", fontsize=16)
    for row, model in enumerate(models):
        for column, layer in enumerate((1, 7, 21, 28)):
            ax = axes[row, column]
            image = ax.imshow(demo[row, column], cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)), labels, rotation=55, ha="right")
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(length=0, labelsize=9, pad=5)
            if row == 0:
                ax.set_title(f"第 {layer} 层", pad=8)
            if column == 0:
                ax.set_ylabel(f"{LABELS[model]}\n发起查询的词元", labelpad=10)
    fig.supxlabel("被关注的词元", fontsize=12)
    fig.colorbar(image, ax=axes, shrink=0.85, pad=0.02, label="注意力权重")
    fig.savefig(output / "demo_heatmaps.png")


def _plot_layers(output, models, scores):
    _, count, depth = scores.shape
    layers = np.arange(1, depth + 1)
    fig = Figure(figsize=(11, 5.7), layout="constrained")
    ax = fig.subplots()
    fig.suptitle(f"各层分给首个词元的平均注意力权重（{count} 段文本）", fontsize=16)
    for model, values in zip(models, scores):
        ax.plot(layers, values.mean(axis=0), color=COLORS[model],
                marker=MARKERS[model], markersize=5, linewidth=2,
                label=f"{LABELS[model]}  {values.mean():.2%}")
    ax.set_xticks(layers)
    ax.set_xlim(0.5, depth + 0.5)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("模型层序号")
    ax.set_ylabel("首词元注意力权重（排除首词元自身）")
    ax.grid(axis="y", color="#DEE4EB")
    ax.legend(title="各模型全部层的均值", loc="upper left", ncol=len(models), frameon=False)
    fig.savefig(output / "layer_attention.png")


def _plot_changes(output, models, scores):
    means = dict(zip(models, scores.mean(axis=2)))
    baseline = means.pop("baseline")
    count = len(baseline)
    positions = np.arange(1, count + 1)
    fig = Figure(figsize=(11, 2.9 * len(means) + 1.1), layout="constrained")
    axes = fig.subplots(len(means), 1, sharex=True, sharey=True, squeeze=False)
    fig.suptitle(f"同一段文本的首词元注意力权重变化（{count} 段，门控减无门控）",
                 fontsize=16)
    for ax, (model, values) in zip(axes[:, 0], means.items()):
        changes = 100 * (values - baseline)
        ax.set_title(f"{LABELS[model]}　平均变化 {changes.mean():+.2f} 个百分点",
                     loc="left", color=COLORS[model], fontsize=12)
        ax.axhline(0, color="#34445C", linewidth=1)
        ax.vlines(positions, 0, changes, color=COLORS[model], alpha=0.5)
        ax.scatter(positions, changes, color=COLORS[model], marker=MARKERS[model], s=24)
        ax.set_xlim(0.3, count + 0.7)
        ax.grid(axis="y", color="#DEE4EB")
        ax.set_axisbelow(True)
    axes[-1, 0].xaxis.set_major_locator(MaxNLocator(nbins=16, integer=True))
    fig.supxlabel("段落序号（按输入顺序）", fontsize=12)
    fig.supylabel("跨层平均权重差（百分点）", fontsize=12)
    fig.savefig(output / "paired_changes.png")


def plot_results(results_dir: Path):
    """读取相同段落上的模型实测结果，将图像保存到结果目录。"""
    with np.load(results_dir / "attention.npz") as data, mpl.rc_context(STYLE):
        models = data["models"].tolist()
        scores = data["scores"]
        _plot_demo(results_dir, models, data["tokens"], data["demo"])
        _plot_layers(results_dir, models, scores)
        if "baseline" in models and len(models) > 1:
            _plot_changes(results_dir, models, scores)
