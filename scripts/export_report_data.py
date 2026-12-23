"""把实验读数转成报告中的矢量图数据与表格行。无需联网、下载权重或启动 TeX。"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import MODELS, ROOT
from gated_attention.evidence_scores import check, read_csv

MODEL_NAMES = ("无门控", "逐头门控", "逐元素门控")
RULES = {"logit": "直接选字母", "reference": "只看问题标题", "density": "问题正文注意力",
         "lift": "比值校准", "difference": "差值校准"}
POSITIONS = ("首段", "中段", "末段")
# 原论文表 4 的 F-Attn；与下方所有本地实测值分开存放。
PAPER_SINK = ("46.7", "7.3", "4.8")


def table(name, rows, split=None):
    body = "\n".join(" & ".join(map(str, row)) + r"\\" for row in rows)
    if split is not None:
        lines = body.splitlines()
        lines.insert(split, r"\midrule")
        body = "\n".join(lines)
    return "\\newcommand{\\" + name + "}{%\n" + body + "\n}"


def series(name, columns, rows):
    body = "\n".join(" ".join(map(str, row)) + r"\\" for row in rows)
    return r"\pgfplotstableread[row sep=\\]{" + "\n" + columns + "\\\\\n" + body + "\n}\\" + name


def attention_data(folder):
    stats = {r["model"]: r for r in read_csv(folder / "summary.csv")}
    with np.load(folder / "attention.npz") as arrays:
        check(tuple(arrays["models"]) == MODELS, "模型顺序")
        scores = arrays["scores"]
        demo = arrays["demo"]
        check(scores.shape == (3, 60, 28) and demo.shape == (3, 4, 8, 8), "复现规模")
        check("".join(arrays["tokens"]).replace("Ġ", " ") ==
              "Sparse gating mechanism mitigates attention sink.", "示例句")
    rows = []
    for i, model in enumerate(MODELS):
        s = stats[model]
        passages = scores[i].mean(axis=-1)
        check(np.isclose(passages.mean(), float(s["excluding_self"])), "首词元平均值")
        rows.append([MODEL_NAMES[i], PAPER_SINK[i], f"{100*passages.mean():.2f}",
                     f"{100*float(s['including_self']):.2f}", f"{100*passages.min():.2f}",
                     f"{100*passages.max():.2f}"])
    yield table("sinkrows", rows)
    means = scores.mean(axis=1).T
    yield series("layerdata", "layer base head elem",
                 [[i+1, *(f"{x*100:.6f}" for x in row)] for i, row in enumerate(means)])
    # 论文示例的第 21 层，展示因果掩码下可见的三角形。第一行保留在图里。
    for name, data in zip(("Base", "Head", "Elem"), demo[:, 2]):
        cells = [f"{i+1}/{j+1}/{100*x:.3f}" for i, row in enumerate(data)
                 for j, x in enumerate(row) if j <= i]
        yield "\\newcommand{\\heat" + name + "}{" + ",".join(cells) + "}"


def evidence_data(folder):
    summaries = {r["model"]: r for r in read_csv(folder / "summary.csv")}
    check(set(summaries) == set(MODELS) and all(r["questions"] == "60" for r in summaries.values()),
          "报告需要三套模型的完整 60 题结果")
    yield series("positiondata", "pos base head elem",
                 [[p, *(summaries[m][f"gold{p}_hits"] for m in MODELS)] for p in (1, 2, 3)])
    yield table("directrows", [
        [title, f"{100*float(s['sink']):.2f}\\%", f"{s['hit']}/180",
         f"{100*float(s['accuracy']):.2f}\\%", f"{s['all_correct']}/60", f"{s['changed']}/60"]
        for title, s in zip(MODEL_NAMES, (summaries[m] for m in MODELS))])

    methods = {(r["model"], r["method"]): r for r in read_csv(folder / "methods.csv")}
    scores, averages, stable = [], [], []
    questions = read_csv(folder / "by_question.csv")
    check(len(questions) == 180, "每模型 60 组换序试验")
    for key, title in RULES.items():
        hits = [int(methods[m, key]["hits"]) for m in MODELS]
        total = sum(hits)
        scores.append([title, *hits, f"{total}/540", f"{100*total/540:.2f}\\%"])
        if key == "reference":
            continue
        counts = [sum(int(r[key+"_hits"]) == j for r in questions) for j in range(4)]
        check(sum(counts) == 180 and sum(i*x for i, x in enumerate(counts)) == total,
              "逐题与逐次命中数不一致")
        averaged = [int(methods[m, key+"_avg"]["hits"]) for m in MODELS]
        averages.append([title, *averaged, f"{sum(averaged)}/180",
                         f"{100*sum(averaged)/180:.2f}\\%"])
        stable.append([len(stable)+1, *counts, sum(int(r[key+"_changed"]) for r in questions)])
    yield table("scorerows", scores)
    yield table("averagerows", averages)
    yield series("stabilitydata", "method zero one two three changed", stable)

    effects = read_csv(folder / "position_effects.csv")
    net, intervals = [], []
    for key in ("lift", "difference"):
        selected = {r["gold_position"]: r for r in effects if r["after"] == key}
        for index, pos in enumerate(("1", "2", "3", "all")):
            e = selected[pos]
            if pos != "all":
                net.append([RULES[key], POSITIONS[index], e["before_hits"], e["after_hits"],
                            e["corrected"], e["lost"], f"{int(e['net']):+d}"])
            intervals.append([len(intervals)+1, *(f"{float(e[k]):.5f}" for k in ("delta_pp", "low_pp", "high_pp"))])
    yield table("changerows", net, split=3)
    yield series("effectdata", "row estimate low high", intervals)


def example(folder):
    """第 4 题同时出现一次纠正和一次退步，按显示顺序保留原段号。"""
    trials = [r for r in read_csv(folder / "predictions.csv")
              if r["model"] == "baseline" and int(r["sample"]) == 4]
    raw = [r for r in read_csv(folder / "raw/baseline.csv") if int(r["sample"]) == 4]
    check(len(trials) == 3 and len(raw) == 9 and
          all(r["title"] == "Normans" and r["gold"] == "39" for r in raw), "第 4 题")
    order_rows, score_rows, diagram = [], [], []
    for t in sorted(trials, key=lambda r: int(r["rotation"])):
        order = sorted((r for r in raw if r["rotation"] == t["rotation"]), key=lambda r: int(r["position"]))
        check("".join(x["label"] for x in order) == "CBA", "示例题字母顺序")
        label = ("原顺序", "左移一段", "左移两段")[int(t["rotation"])]
        order_rows.append([label, *(x["paragraph"] for x in order), t["gold_label"],
                           t["pred_label"], t["logit_paragraph"]])
        if t["rotation"] == "2":
            continue
        for r in order:
            b, d = (float(r[x]) for x in ("reference", "density"))
            values = [1000*b, 1000*d, float(r["lift"]), 1000*(d-b)]
            nums = [f"{v:.3f}" for v in values]
            if t["rotation"] == "1":
                # 图 5 与表 5 使用相同记录。先核对原始精度的对数比值，再格式化数字。
                check(b > 0 and d > 0 and np.isclose(np.log(d / b), values[2]), "示例段落比值")
                diagram.append([r["paragraph"], *nums[:3],
                                int(r["paragraph"] == t["density_paragraph"]),
                                int(r["paragraph"] == t["lift_paragraph"])])
            for k, key in enumerate(("density", "lift", "difference"), 1):
                if r["paragraph"] == t[key+"_paragraph"]:
                    nums[k] = r"\textbf{" + nums[k] + "}"
            score_rows.append([label if r["position"] == "1" else "", r["label"], r["paragraph"], *nums])
    check([row[0] for row in diagram] == ["24", "39", "38"], "图 5 的段落次序")
    yield series("exampledata", "paragraph ref density lift bestdensity bestlift", diagram)
    yield table("orderrows", order_rows)
    yield table("examplerows", score_rows, split=3)


def render(results):
    blocks = ["% 由 scripts/export_report_data.py 从 results 生成，请勿手工编辑。",
              *attention_data(results / "attention"), *evidence_data(results / "evidence"),
              *example(results / "evidence")]
    return ("\n\n".join(blocks) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"), help="包含 attention 和 evidence 的目录")
    parser.add_argument("--output", type=Path, default=Path("report/experiment-data.tex"))
    parser.add_argument("--check", action="store_true", help="仅检查报告数据是否与实验结果一致")
    args = parser.parse_args()
    out = ROOT / args.output
    contents = render(ROOT / args.results)
    if args.check:
        if not out.exists() or out.read_bytes() != contents:
            parser.error("报告数据缺失或已过期，请重新生成")
        print("报告绘图与制表数据一致")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(contents)
        print(f"已生成 {out.name}")


if __name__ == "__main__":
    main()
