"""根据证据定位统计值绘图，沿用首词元实验配色。"""
import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .plot_attention import LABELS, COLORS, STYLE, MARKERS


def _axis(ax, labels):
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 1.09)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DFE6EA", linewidth=.75)
    ax.tick_params(length=0, pad=6)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#A9B9C1")


def _bars(ax, names, values, show_counts=False):
    width = .76 / len(names)
    for k, name in enumerate(names):
        coords = np.arange(len(values[k])) + (k-(len(names)-1)/2)*width
        y = np.asarray(values[k])
        bars = ax.bar(coords, y, width*.91, color=COLORS[name], label=LABELS[name], zorder=2)
        if show_counts:
            ax.bar_label(bars, [f"{v:.1%}" for v in y], padding=3, fontsize=9, color=COLORS[name])
    ax.axhline(1/3, color="#7A8790", ls="--", lw=1.1, zorder=1)


def _position(output, summaries):
    names = [s["model"] for s in summaries]
    count = summaries[0]["questions"]
    fig = Figure(figsize=(12, 5.4))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.06, right=.98, top=.74, bottom=.18, wspace=.20)
    fig.suptitle("正确段落放在哪里，模型更容易选对？", y=.975, size=17, weight="bold")
    left.set_title(f"按正确段落的位置统计命中率（每个位置 {count} 题）", pad=12)
    right.set_title(f"按字母统计选择比例（每套模型 {3*count} 次）", pad=12)
    _axis(left, ["首段", "中段", "末段"])
    _axis(right, list("ABC"))
    _bars(left, names, [[s[f"gold{p}_hits"]/count for p in (1, 2, 3)] for s in summaries], True)
    _bars(right, names, [[s[f"chosen_{c}"]/s["trials"] for c in "ABC"] for s in summaries], True)
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .90),
               ncol=len(names), frameon=False)
    fig.text(.5, .045, "虚线为三等分时的 33.3%。每道题中，正确段落恰好对应 A、B、C 各一次。", ha="center", size=10)
    fig.savefig(output / "position.png")


def _methods(output, summaries, rows):
    names = [s["model"] for s in summaries]
    rate = {(r["model"], r["method"]): r["accuracy"] for r in rows}
    fig = Figure(figsize=(13.5, 6.6))
    ax = fig.subplots()
    fig.subplots_adjust(left=.075, right=.98, top=.77, bottom=.19)
    fig.suptitle("同一批候选段，换一种评分方法会怎样？", y=.965, size=17, weight="bold")
    keys = ["logit", "reference", "density", "lift", "difference",
            "logit_avg", "density_avg", "lift_avg", "difference_avg"]
    _axis(ax, ["字母输出", "提问前", "问题注意力", "相对增幅", "差值*", "字母输出", "问题注意力", "相对增幅", "差值*"])
    _bars(ax, names, [[rate[name, key] for key in keys] for name in names])
    ax.set_ylabel("证据定位命中率", labelpad=9)
    ax.axvline(4.5, color="#94A4B1", lw=.9, ls=":")
    bm25 = rate["lexical", "bm25"]
    ax.axhline(bm25, color="#8C4F81", lw=1.6, ls="--", label=f"BM25  {bm25:.1%}", zorder=3)
    ax.set_xlim(-.53, 8.53)
    ax.text(2, 1.12, "每次输入独立选段", ha="center", size=12)
    ax.text(6.5, 1.12, "按原段号对齐后三序平均", ha="center", size=12)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=len(names)+1, frameon=False,
               bbox_to_anchor=(.50, .90))
    fig.text(.52, .067, "相对增幅取提问前后注意力比值的对数。* 差值为事后补充对照，计算时用问题正文的平均注意力减去标题的平均注意力。灰色虚线为随机三选一。", ha="center", size=10)
    fig.savefig(output / "methods.png")


def _paired(output, summaries, pairs):
    models = [s["model"] for s in summaries if s["model"] != "baseline"]
    if not models or not any(s["model"] == "baseline" for s in summaries):
        return
    metrics = ["logit", "pos1_hit", "pos2_hit", "pos3_hit", "all_correct", "logit_avg", "lift_avg"]
    labels = ["直接选段 · 总体", "证据在首段", "证据在中段", "证据在末段", "三次全对", "三序平均 · 字母输出", "三序平均 · 相对增幅"]
    data = {(r["model"], r["metric"]): r for r in pairs if r["model"] != "baseline"
            and r["versus_model"] == "baseline" and r["metric"] == r["versus_metric"]}
    fig = Figure(figsize=(10.5, 6.3))
    ax = fig.subplots()
    fig.subplots_adjust(left=.215, right=.94, top=.815, bottom=.16)
    fig.suptitle("与无门控模型相比，选段表现相差多少？", size=17, y=.975, weight="bold")
    y = np.arange(len(metrics))
    for k, model in enumerate(models):
        rows = [data[model, key] for key in metrics]
        ys = y + (k-(len(models)-1)/2)*.29
        color = COLORS[model]
        ax.hlines(ys, [r["low_pp"] for r in rows], [r["high_pp"] for r in rows], color=color, lw=2)
        ax.scatter([r["delta_pp"] for r in rows], ys, color=color, marker=MARKERS[model],
                   s=54, label=LABELS[model], zorder=3)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(y)-.5, -.5)
    ax.axvline(0, color="#546A80", ls="--", lw=1)
    ax.grid(axis="x", color="#DFE6EA", linewidth=.75)
    ax.set_axisbelow(True)
    for side in ("bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_xlabel("门控模型减去无门控模型（百分点）", labelpad=8)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=len(models),
               bbox_to_anchor=(.50, .91), frameon=False)
    fig.text(.52, .025, "标记表示配对差值，横线表示按文章重采样得到的 95% 区间。正值表示门控模型命中率更高。", ha="center", size=10)
    fig.savefig(output / "paired.png")


def _position_effects(output, effects):
    """用同一横轴展示两种校准的边际收益；区间均由整篇文章重采样。"""
    fig = Figure(figsize=(12.4, 5.0))
    axes = fig.subplots(1, 2, sharex=True)
    fig.subplots_adjust(left=.085, right=.962, bottom=.23, top=.75, wspace=.22)
    fig.suptitle("校准前后，哪些位置的命中率发生了变化？", y=.976, size=16, weight="bold")
    contrasts = [("lift", "比值校准 − 问题注意力"), ("difference", "差值校准 − 比值校准")]
    for ax, (method, title) in zip(axes, contrasts):
        values = {str(r["gold_position"]): r for r in effects if r["after"] == method}
        ax.set_title(title, pad=12, fontsize=13)
        ax.axvline(0, color="#657589", lw=1, ls="--")
        ax.axhline(.55, color="#DCE2E9", lw=.8)
        for i, pos in enumerate(("all", "3", "2", "1")):
            row = values[pos]
            x, low, high = (row[k] for k in ("delta_pp", "low_pp", "high_pp"))
            c = "#263951" if i == 0 else ("#007975" if x >= 0 else "#AE4A14")
            ax.hlines(i, low, high, color=c, linewidth=1.8)
            ax.vlines([low, high], i-.07, i+.07, color=c, linewidth=1.3)
            ax.scatter(x, i, color=c, s=40, marker="D" if not i else "o", zorder=3)
            ax.text(x, i+.15, f"{x:+.2f}", color=c, ha="center", va="bottom", size=10)
        ax.set_xlim(-20, 28)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_ylim(-.4, 3.68)
        ax.set_yticks([3, 2, 1, 0], ["首段", "中段", "末段", "总体"])
        ax.set_xlabel("命中率差（百分点）", labelpad=6)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color("#97A2AF")
        ax.tick_params(length=0, pad=5)
    total = next(r for r in effects if r["gold_position"] == "all")
    note = (f'{total["articles"]} 篇文章，{total["questions"]} 道题，{total["models"]} 套模型。'
            '点为同一输入上的命中率差，横线为按文章配对重采样得到的 95% 区间。')
    fig.text(.5, .035, note, ha="center", fontsize=10)
    fig.savefig(output / "position_effects.png")


def plot_results(output, summaries, methods, pairs, effects):
    with mpl.rc_context(STYLE):
        _position(output, summaries)
        _methods(output, summaries, methods)
        _paired(output, summaries, pairs)
        _position_effects(output, effects)
