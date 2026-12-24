"""离线核对证据题单、候选分数与配对统计。"""

import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import ROOT, MODELS
from gated_attention.evidence_data import write_csv
from gated_attention.evidence_scores import (
    SCORES, evaluate, load_model, load_spec, paired_rows, pick, position_effects, read_csv,
)


SPEC = ROOT / "data/evidence"
RESULT = ROOT / "results/evidence"


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries, cls.features = load_spec(SPEC)

    def test_fixed_design(self):
        self.assertEqual(len(self.entries), 60)
        self.assertEqual(len(self.features), 180)
        self.assertEqual(Counter(Counter(e["title"] for e in self.entries).values()), {2: 30})
        self.assertEqual(Counter(e["labels"] for e in self.entries),
                         dict.fromkeys(["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"], 10))
        self.assertEqual(len({f["input_sha256"] for f in self.features.values()}), 60)
        for i, e in enumerate(self.entries, 1):
            inputs = [self.features[i, n] for n in e["paragraphs"]]
            self.assertEqual(len({f["input_sha256"] for f in inputs}), 1)
            self.assertEqual(len({f["tokens"] for f in inputs}), 1)
            self.assertTrue(all(25 <= int(f["span_tokens"]) <= 128 for f in inputs))

    def test_reviewed_distractor_overlap(self):
        """核对最终题单的 120 个干扰段，区分初筛与人工复核后的词面条件。"""
        revised = {i for i, e in enumerate(self.entries, 1) if "review" in e}
        self.assertEqual(revised, {12, 17, 20, 23, 36, 51, 54, 57})
        overlaps = {(i, n): int(self.features[i, n]["overlap"])
                    for i, entry in enumerate(self.entries, 1)
                    for n in entry["paragraphs"] if n != entry["gold"]}
        self.assertEqual(len(overlaps), 120)
        self.assertEqual({k: n for k, n in overlaps.items() if n < 1}, {(12, 5): 0})

    def test_alignment_removes_constant_label_preference(self):
        # 模拟固定偏爱字母 A，但正确段在每个位置都额外获得 1 分。
        # 单次只能对一次。按原段编号平均后，三个候选的字母偏好恰好抵消。
        e = dict(self.entries[0], labels="CAB")
        group = {}
        for r in range(3):
            for p, label in enumerate(e["labels"], 1):
                n = e["paragraphs"][(r+p-1) % 3]
                group[r, p] = dict(paragraph=n, position=p, label=label, sink=.2,
                                   logit=10*(label == "A") + (n == e["gold"]),
                                   reference=.001, density=.001, lift=0., difference=0.)
        trials, question = evaluate("example", 1, e, group, self.features)
        self.assertEqual([t["pred_label"] for t in trials], ["A"]*3)
        self.assertEqual(question["logit_hits"], 1)
        self.assertEqual(question["logit_changed"], 1)
        self.assertEqual(question["logit_avg_hit"], 1)
        self.assertEqual(question["logit_avg_tie"], 0)
        self.assertEqual(question["lift_avg_tie"], 1)
        self.assertEqual(pick({12: 1., 5: 1., 3: 0.}), (5, 1))

    def test_same_models_have_zero_paired_difference(self):
        rows = []
        for i in range(4):
            row = dict(id=i, title=i//2, sink=.4, bm25_hit=1, pos1_hit=1, pos2_hit=0, pos3_hit=0)
            for s in SCORES:
                row[s+"_hits"] = 1
                row[s+"_avg_hit"] = 1
            rows.append(row)
        comparisons = paired_rows({"baseline": rows, "gate_headwise": rows}, 100, 123)
        inter = [r for r in comparisons if r["versus_model"] == "baseline" and r["model"] != "baseline"]
        self.assertTrue(inter)
        for row in inter:
            self.assertEqual((row["delta_pp"], row["low_pp"], row["high_pp"]), (0., 0., 0.))
            self.assertEqual(row["articles"], 2)

    def test_cross_model_comparison_keeps_questions_paired(self):
        # 两个模型分别在两题上有得有失。合并后每一道题的差值均为零。
        models = {"baseline": [], "gate_headwise": []}
        for m, rows in enumerate(models.values()):
            for i in range(2):
                row = dict(id=i, title=str(i), sink=.1, bm25_hit=0, pos1_hit=0, pos2_hit=0, pos3_hit=0)
                for s in SCORES:
                    row[s+"_hits"] = 0
                    row[s+"_avg_hit"] = 0
                row["difference_hits"] = 3 if m == i else 0
                row["lift_hits"] = 3 - row["difference_hits"]
                rows.append(row)
        result = next(r for r in paired_rows(models, 500, 42)
                      if r["model"] == "model_mean" and r["metric"] == "difference"
                      and r["versus_metric"] == "lift")
        self.assertEqual((result["questions"], result["equal"]), (2, 2))
        self.assertEqual((result["low_pp"], result["high_pp"]), (0., 0.))

    def test_position_effects_reconcile_paired_totals(self):
        trials = read_csv(RESULT / "predictions.csv")
        effects = position_effects(trials, 10000, 20251213)
        published = read_csv(RESULT / "position_effects.csv")
        paired = {(r["versus_metric"], r["metric"]): r for r in read_csv(RESULT / "paired.csv")
                  if r["model"] == "model_mean"}
        self.assertEqual(len(effects), 12)
        self.assertEqual(len(published), 12)
        for row, saved in zip(effects, published):
            for key in row:
                if isinstance(row[key], float):
                    self.assertAlmostEqual(row[key], float(saved[key]))
                else:
                    self.assertEqual(str(row[key]), saved[key])
            self.assertEqual(row["net"], row["corrected"]-row["lost"])
            self.assertEqual(row["net"], row["after_hits"]-row["before_hits"])
            if row["gold_position"] == "all":
                self.assertEqual(row["trials"], 540)
                other = paired[row["before"], row["after"]]
                for key in ("delta_pp", "low_pp", "high_pp"):
                    self.assertAlmostEqual(row[key], float(other[key]))
            else:
                self.assertEqual(row["trials"], 180)
        changes = [(r["corrected"], r["lost"]) for r in effects if r["after"] == "lift"]
        self.assertEqual(changes, [(14, 0), (31, 0), (0, 17), (45, 17)])

    def test_position_effects_validate_design(self):
        # 同一文章内两题的效果抵消，按文章重采样应始终得到零。
        rows = [dict(id=i, title=i//2, model="m", gold_position=p, logit_hit=0,
                     density_hit=i%2, lift_hit=1-i%2, difference_hit=0)
                for i in range(4) for p in (1, 2, 3)]
        a = position_effects(rows, 200, 7)
        self.assertEqual(a, position_effects(rows[::-1], 200, 7))
        for r in a:
            if r["after"] == "lift":
                self.assertEqual((r["low_pp"], r["high_pp"]), (0., 0.))
        for invalid in (rows[:-1], rows+[rows[0]], [dict(rows[0], lift_hit=2)]+rows[1:]):
            with self.assertRaises(ValueError):
                position_effects(invalid, 100, 7)

    def test_reject_corrupted_input(self):
        # 仅读取已发布的前九行，负例放在临时目录中，不覆盖任何实验文件。
        raw = RESULT / "raw/baseline.csv"
        if not raw.exists():
            self.skipTest("未提供原始分数")
        original = read_csv(raw)[:9]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / raw.name
            for key, bad in (("label", "X"), ("input_sha256", "bad"), ("logit", "nan"),
                             ("lift", "900"), ("gold", "-1")):
                write_csv(path, [dict(original[0], **{key: bad}), *original[1:]])
                with self.assertRaises(ValueError):
                    load_model(path.parent, "baseline", self.entries, self.features)
            for rows in (original[1:], original + original[:1]):
                write_csv(path, rows)
                with self.assertRaises(ValueError):
                    load_model(path.parent, "baseline", self.entries, self.features)

    def test_recount_published_predictions(self):
        """从打分表直接重算，独立核对三次全对、改选、三序平均、按位置计数。"""
        if not (RESULT / "summary.csv").exists():
            self.skipTest("尚未汇总")
        summaries = {row["model"]: row for row in read_csv(RESULT / "summary.csv")}
        by_question = {(row["model"], int(row["sample"])): row for row in read_csv(RESULT / "by_question.csv")}
        published = {(r["model"], int(r["sample"]), int(r["rotation"])): r
                     for r in read_csv(RESULT / "predictions.csv")}
        self.assertEqual(len(published), 540)
        self.assertEqual(len(by_question), 180)
        for model in MODELS:
            raw = read_csv(RESULT / "raw" / (model + ".csv"))
            self.assertEqual(len(raw), 540)
            for row in raw:
                row["difference"] = float(row["density"]) - float(row["reference"])
            hits, balanced = Counter(), Counter()
            all_ok = changed = 0
            for i, entry in enumerate(self.entries, 1):
                rows = [r for r in raw if int(r["sample"]) == i]
                answers = []
                for r in range(3):
                    candidates = [x for x in rows if int(x["rotation"]) == r]
                    self.assertEqual(len(candidates), 3)
                    correct = next(x for x in candidates if int(x["paragraph"]) == entry["gold"])
                    balanced[correct["position"], correct["label"]] += 1
                    for method in SCORES:
                        best = min(candidates, key=lambda x: (-float(x[method]), int(x["paragraph"])))
                        self.assertEqual(best["paragraph"], published[model, i, r][method+"_paragraph"])
                    answers.append(int(published[model, i, r]["logit_paragraph"]))
                    hits[correct["position"]] += answers[-1] == entry["gold"]
                changed += len(set(answers)) > 1
                all_ok += answers.count(entry["gold"]) == 3
                for method in SCORES:
                    scores = {n: mean(float(x[method]) for x in rows if int(x["paragraph"]) == n)
                              for n in entry["paragraphs"]}
                    best = min(scores, key=lambda n: (-scores[n], n))
                    self.assertEqual(best, int(by_question[model, i][method+"_avg_paragraph"]))
            self.assertEqual(sorted(balanced.values()), [20]*9)
            summary = summaries[model]
            self.assertEqual(all_ok, int(summary["all_correct"]))
            self.assertEqual(changed, int(summary["changed"]))
            for p in "123":
                self.assertEqual(hits[p], int(summary[f"gold{p}_hits"]))
            self.assertTrue(math.isclose(sum(hits.values())/180, float(summary["accuracy"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
