"""从首列权重与示例注意力矩阵独立复核发布结果，无需下载模型。"""

import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gated_attention import MODELS, ROOT

RESULT = ROOT / "results/attention"


def read_table(name):
    with (RESULT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = json.loads((RESULT / "inputs.json").read_text(encoding="utf-8"))
        with np.load(RESULT / "attention.npz") as data:
            cls.arrays = dict(data)

    def test_input_alignment(self):
        samples = self.inputs["samples"]
        self.assertEqual(tuple(self.inputs["models"]), MODELS)
        self.assertEqual(tuple(self.arrays["models"]), MODELS)
        self.assertEqual(len(samples), 60)
        self.assertEqual(len({s["title"] for s in samples}), 48)
        self.assertEqual(len({(s["title"], s["paragraph"]) for s in samples}), 60)
        self.assertTrue(all(len(s["ids"]) == 64 for s in samples))
        np.testing.assert_array_equal(self.arrays["sample_numbers"], np.arange(1, 61))
        np.testing.assert_array_equal(self.arrays["tokens"], self.inputs["demo_tokens"])

    def test_first_column_statistics(self):
        first = self.arrays["first_column"]
        self.assertEqual(first.shape, (3, 60, 28, 64))
        self.assertTrue(np.all((first >= 0) & (first <= 1)))
        np.testing.assert_allclose(first[..., 0], 1)
        summary = read_table("summary.csv")
        layers = read_table("by_layer.csv")
        passages = read_table("by_passage.csv")
        self.assertEqual([r["model"] for r in summary], list(MODELS))
        for field, start in (("excluding_self", 1), ("including_self", 0)):
            means = first[..., start:].mean(-1, dtype=np.float64)
            if start == 1:
                np.testing.assert_allclose(means, self.arrays["scores"])
            np.testing.assert_allclose(means.mean((1, 2)), [float(r[field]) for r in summary])
            for i, name in enumerate(MODELS):
                by_layer = [float(r[field]) for r in layers if r["model"] == name]
                by_sample = [float(r[field]) for r in passages if r["model"] == name]
                np.testing.assert_allclose(means[i].mean(0), by_layer)
                np.testing.assert_allclose(means[i].mean(1), by_sample)

    def test_demo_attention_and_color_counts(self):
        demo = self.arrays["demo"]
        self.assertEqual(demo.shape, (3, 4, 8, 8))
        np.testing.assert_allclose(np.triu(demo, k=1), 0)
        np.testing.assert_allclose(demo.sum(-1), 1, atol=1e-6)
        comparison = read_table("demo_comparison.csv")
        keys = [(r["model"], int(r["layer"])) for r in comparison]
        self.assertEqual(keys, [(m, n) for m in MODELS for n in (1, 7, 21, 28)])
        self.assertEqual(sum(int(r["all_cells"]) for r in comparison), 768)
        self.assertEqual(sum(int(r["matching_cells"]) for r in comparison), 765)
        self.assertLessEqual(max(int(r["max_channel_difference"]) for r in comparison), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
