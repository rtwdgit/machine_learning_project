"""离线核对题单和原始记录，按原段编号配对评分。无需加载权重或访问网络。"""
import csv
import json
import math
from collections import Counter, defaultdict
from statistics import mean

import numpy as np

RAW_SCORES = ("logit", "density", "reference", "lift")
SCORES = (*RAW_SCORES, "difference")
LEXICAL = ("overlap", "bm25")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, label):
    if not condition:
        raise ValueError(f"记录不一致，请检查 {label}")


def load_spec(source):
    entries = json.loads((source / "questions.json").read_text(encoding="utf-8"))["questions"]
    features = {}
    seen = set()
    for i, entry in enumerate(entries, 1):
        numbers = entry["paragraphs"]
        check(len(set(numbers)) == len(numbers) == 3 and entry["gold"] in numbers, i)
        check(sorted(entry["labels"]) == list("ABC"), i)
        for n in numbers:
            key = (entry["title"], n)
            check(key not in seen, key)
            seen.add(key)
    check(len({e["id"] for e in entries}) == len(entries), "题目 ID")
    for row in read_csv(source / "candidates.csv"):
        i, p = int(row["sample"]), int(row["paragraph"])
        check(1 <= i <= len(entries) and (i, p) not in features, (i, p))
        e = entries[i-1]
        check(row["id"] == e["id"] and p in e["paragraphs"], e["id"])
        check(all(math.isfinite(float(row[s])) for s in LEXICAL), (i, p))
        features[i, p] = row
    check(len(features) == 3*len(entries), "候选段不齐")
    return entries, features


def load_model(raw, model, entries, features):
    """核对同题输入、旋转方向、位置与标签。忽略文件行序，拒绝缺行或重复。"""
    groups = defaultdict(dict)
    for row in read_csv(raw / (model + ".csv")):
        i, r, pos = (int(row[k]) for k in ("sample", "rotation", "position"))
        key = (model, i, r, pos)
        check(1 <= i <= len(entries) and 0 <= r < 3 and 1 <= pos <= 3, key)
        check((r, pos) not in groups[i], key)
        e = entries[i-1]
        n = e["paragraphs"][(pos-1+r) % 3]
        f = features[i, n]
        check(row["model"] == model and row["title"] == e["title"] and row["id"] == e["id"], key)
        check(int(row["gold"]) == e["gold"] and int(row["paragraph"]) == n, key)
        check(row["label"] == e["labels"][pos-1], key)
        check(all(row[k] == f[k] for k in ("input_sha256", "tokens", "span_tokens")), key)
        scores = {k: float(row[k]) for k in (*RAW_SCORES, "sink")}
        check(all(math.isfinite(v) for v in scores.values()), key)
        check(0 < scores["density"] <= 1 and 0 < scores["reference"] <= 1 and 0 <= scores["sink"] <= 1, key)
        check(math.isclose(scores["lift"], math.log(scores["density"] / scores["reference"]),
                           abs_tol=1e-12), key)
        # 事后对照仅使用已经保存的两个读数，不需要另跑模型或修改原始记录。
        scores["difference"] = scores["density"] - scores["reference"]
        groups[i][r, pos] = dict(paragraph=n, position=pos, label=row["label"], **scores)
    check(groups, model)
    for i, group in groups.items():
        check(len(group) == 9, (model, i, "每题需要三次旋转各三个候选"))
        for r in range(3):
            check(len({group[r, p]["sink"] for p in (1, 2, 3)}) == 1, (model, i, r, "首词权重"))
    return groups


def pick(scores):
    best = max(scores.values())
    winners = [n for n, score in scores.items() if score == best]
    return min(winners), int(len(winners) > 1)


def evaluate(model, i, entry, group, features):
    gold = entry["gold"]
    common = dict(model=model, sample=i, id=entry["id"], title=entry["title"], gold=gold)
    question = dict(common)
    trials, totals = [], {s: defaultdict(list) for s in SCORES}
    for r in range(3):
        # 字典的键是文章内段号。同一段每次换到新的位置和标签。
        passages = {row["paragraph"]: row for row in (group[r, p] for p in (1, 2, 3))}
        correct = passages[gold]
        trial = dict(common, rotation=r, gold_position=correct["position"], gold_label=correct["label"],
                     sink=correct["sink"])
        for score in SCORES:
            values = {n: row[score] for n, row in passages.items()}
            for n, value in values.items():
                totals[score][n].append(value)
            pred, tie = pick(values)
            trial[score + "_paragraph"] = pred
            trial[score + "_hit"] = int(pred == gold)
            trial[score + "_tie"] = tie
            if score == "logit":
                trial.update(pred_position=passages[pred]["position"], pred_label=passages[pred]["label"])
        trials.append(trial)

    question["sink"] = mean(t["sink"] for t in trials)
    for score in SCORES:
        aligned = {n: mean(values) for n, values in totals[score].items()}
        pred, tie = pick(aligned)
        question[score + "_hits"] = sum(t[score + "_hit"] for t in trials)
        question[score + "_changed"] = int(len({t[score + "_paragraph"] for t in trials}) > 1)
        question[score + "_avg_paragraph"] = pred
        question[score + "_avg_hit"] = int(pred == gold)
        question[score + "_avg_tie"] = tie
    for score in LEXICAL:
        pred, tie = pick({n: float(features[i, n][score]) for n in entry["paragraphs"]})
        question[score + "_paragraph"] = pred
        question[score + "_hit"] = int(pred == gold)
        question[score + "_tie"] = tie
    for t in trials:
        question[f"pos{t['gold_position']}_hit"] = t["logit_hit"]
    return trials, question


def model_summary(model, trials, questions):
    label_counts = Counter(t["pred_label"] for t in trials)
    pos_counts = Counter(t["pred_position"] for t in trials)
    result = dict(model=model, questions=len(questions), trials=len(trials),
                  sink=mean(q["sink"] for q in questions),
                  hit=sum(t["logit_hit"] for t in trials), accuracy=mean(t["logit_hit"] for t in trials),
                  all_correct=sum(q["logit_hits"] == 3 for q in questions),
                  changed=sum(q["logit_changed"] for q in questions))
    for p in range(1, 4):
        result[f"gold{p}_hits"] = sum(q[f"pos{p}_hit"] for q in questions)
        result[f"chosen_pos{p}"] = pos_counts[p]
    for letter in "ABC":
        result[f"chosen_{letter}"] = label_counts[letter]
    return result


def method_rows(model, trials, questions):
    rows = []
    for score in SCORES:
        rows.append(dict(model=model, method=score, forwards=1, total=len(trials),
                         hits=sum(t[score+"_hit"] for t in trials), ties=sum(t[score+"_tie"] for t in trials),
                         all_correct=sum(q[score+"_hits"] == 3 for q in questions),
                         changed=sum(q[score+"_changed"] for q in questions)))
        rows.append(dict(model=model, method=score+"_avg", forwards=3, total=len(questions),
                         hits=sum(q[score+"_avg_hit"] for q in questions),
                         ties=sum(q[score+"_avg_tie"] for q in questions), all_correct="", changed=""))
    for row in rows:
        row["accuracy"] = row["hits"]/row["total"]
    return rows


def lexical_rows(questions):
    rows = []
    for score in LEXICAL:
        hits = sum(q[score+"_hit"] for q in questions)
        rows.append(dict(model="lexical", method=score, forwards=0, total=len(questions), hits=hits,
                         ties=sum(q[score+"_tie"] for q in questions), all_correct="", changed="",
                         accuracy=hits/len(questions)))
    return rows


def position_effects(trials, repetitions, seed):
    """同题、同模型、同排列配对，按证据所在位置区分纠错和新增错误。"""
    comparisons = (("logit", "density"), ("density", "lift"), ("lift", "difference"))
    observed = set()
    questions = {}
    models = set()
    for t in trials:
        q, m, p = t["id"], t["model"], int(t["gold_position"])
        check(p in (1, 2, 3) and (q, m, p) not in observed, "正确位置重复或越界")
        observed.add((q, m, p))
        models.add(m)
        check(questions.setdefault(q, t["title"]) == t["title"], "同题文章不一致")
    check(trials and len(observed) == len(questions)*len(models)*3, "题目、模型或位置缺失")

    # 一次抽取整篇文章，保留题内各模型和排列的配对。分母随抽中的文章变化。
    articles, group = np.unique([t["title"] for t in trials], return_inverse=True)
    draws = np.random.default_rng(seed).integers(len(articles), size=(repetitions, len(articles)))
    positions = np.array([int(t["gold_position"]) for t in trials])
    hits = {key: np.array([int(t[key+"_hit"]) for t in trials])
            for key in ("logit", "density", "lift", "difference")}
    check(all(np.isin(values, (0, 1)).all() for values in hits.values()), "命中标记")
    result = []
    for before, after in comparisons:
        for p in (1, 2, 3, 0):
            use = (positions == p) if p else np.ones(len(group), dtype=bool)
            previous, current = hits[before][use], hits[after][use]
            delta = current - previous
            sizes = np.bincount(group[use])
            totals = np.bincount(group[use], weights=delta)
            boot = totals[draws].sum(axis=1) / sizes[draws].sum(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            result.append(dict(
                before=before, after=after, gold_position=p or "all",
                articles=len(articles), questions=len(questions), models=len(models),
                trials=len(previous), before_hits=int(previous.sum()), after_hits=int(current.sum()),
                corrected=int((delta == 1).sum()), lost=int((delta == -1).sum()),
                net=int(delta.sum()), delta_pp=100*delta.mean(), low_pp=100*lo, high_pp=100*hi,
            ))
    return result


def paired_rows(by_model, repetitions, seed):
    """同一重采样矩阵用于各项比较。每次抽取整篇文章，同题所有顺序保持配对。"""
    first = next(iter(by_model.values()))
    names = [q["title"] for q in first]
    titles, group = np.unique(names, return_inverse=True)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(titles), size=(repetitions, len(titles)))
    sizes = np.bincount(group)[draws].sum(axis=1)
    metrics = {}
    rows = []
    for model, questions in by_model.items():
        check([q["id"] for q in first] == [q["id"] for q in questions], "模型题号未对齐")
        for s in SCORES:
            metrics[model, s] = np.array([q[s+"_hits"]/3 for q in questions])
            metrics[model, s+"_avg"] = np.array([q[s+"_avg_hit"] for q in questions])
        metrics[model, "all_correct"] = np.array([int(q["logit_hits"] == 3) for q in questions])
        for key in ("sink", "pos1_hit", "pos2_hit", "pos3_hit"):
            metrics[model, key] = np.array([q[key] for q in questions])
    metrics["lexical", "bm25"] = np.array([q["bm25_hit"] for q in first])

    def compare(left, right):
        delta = metrics[left] - metrics[right]
        sums = np.bincount(group, weights=delta)
        boot = sums[draws].sum(axis=1)/sizes
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(dict(model=left[0], metric=left[1], versus_model=right[0], versus_metric=right[1],
                         questions=len(delta), articles=len(titles), delta_pp=100*delta.mean(),
                         low_pp=100*lo, high_pp=100*hi, higher=int(sum(delta > 0)),
                         equal=int(sum(delta == 0)), lower=int(sum(delta < 0))))

    for model in by_model:
        if model != "baseline" and "baseline" in by_model:
            for key in ("logit", "pos1_hit", "pos2_hit", "pos3_hit", "all_correct", "sink",
                        "logit_avg", "density", "lift", "lift_avg"):
                compare((model, key), ("baseline", key))
        for a, b in (("logit_avg", "logit"), ("density", "logit"), ("lift", "logit"),
                     ("lift", "density"), ("lift_avg", "lift"), ("lift_avg", "logit_avg"),
                     ("lift_avg", "density_avg"), ("pos2_hit", "pos1_hit"), ("pos2_hit", "pos3_hit"),
                     ("difference", "density"), ("difference", "lift"), ("difference_avg", "lift_avg")):
            compare((model, a), (model, b))
        for key in ("logit", "logit_avg", "density", "lift", "lift_avg", "difference", "difference_avg"):
            compare((model, key), ("lexical", "bm25"))
    # 在同一题内先汇总所有模型及排列，再以文章为单位抽样。模型数不增加独立题数。
    if len(by_model) > 1:
        for key in ("logit", "density", "lift", "difference"):
            metrics["model_mean", key] = np.mean([metrics[m, key] for m in by_model], axis=0)
        for a, b in (("density", "logit"), ("lift", "density"), ("difference", "density"),
                     ("difference", "lift")):
            compare(("model_mean", a), ("model_mean", b))
    return rows
