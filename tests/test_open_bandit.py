import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from open_bandit import evaluate, load_cells


def cell(arm, day, item, p, n, y):
    return {"arm": arm, "day": f"2019-11-{day}", "item": item, "p": p, "impressions": n, "clicks": y}


class OpenBanditTests(unittest.TestCase):
    def setUp(self):
        self.cells = [
            cell("bts", 26, 0, .5, 20, 0), cell("bts", 26, 1, .5, 20, 20),
            cell("bts", 27, 0, .75, 30, 0), cell("bts", 27, 1, .25, 10, 10),
            cell("random", 27, 0, .5, 8, 0), cell("random", 27, 1, .5, 8, 8),
        ]

    def test_known_policy_value(self):
        result = evaluate(self.cells, items=2)
        for key in ["ips", "snips", "direct", "dr", "randomized_reference_day_standardized"]:
            self.assertAlmostEqual(result["estimates"][key], .5)
        self.assertAlmostEqual(result["estimates"]["logging_policy_ctr"], .25)
        self.assertAlmostEqual(result["effective_sample_size"], 30)

    def test_comparison_reweights_random_days_by_bts_exposure(self):
        self.cells.extend([cell("bts", 28, 0, .5, 120, 0), cell("random", 28, 0, .5, 10, 10)])
        result = evaluate(self.cells, items=2)
        self.assertAlmostEqual(result["estimates"]["randomized_reference_day_standardized"], .875)

    def test_fit_ignores_later_rewards(self):
        before = evaluate(self.cells, items=2)
        self.cells[2]["clicks"] = 30
        after = evaluate(self.cells, items=2)
        self.assertEqual(before["estimates"]["direct"], after["estimates"]["direct"])
        self.assertNotEqual(before["estimates"]["dr"], after["estimates"]["dr"])

    def test_rejects_invalid_or_missing_support(self):
        for value in [float("nan"), float("inf"), 0, -0.1, 1.1]:
            with self.subTest(p=value):
                self.cells[2]["p"] = value
                with self.assertRaises(ValueError):
                    evaluate(self.cells, items=2)
        self.cells[2]["p"] = .75
        with self.assertRaisesRegex(ValueError, "no logged impressions"):
            evaluate(self.cells[:3] + self.cells[4:], items=2)
        with self.assertRaisesRegex(ValueError, "both logging policies"):
            evaluate(self.cells + [cell("random", 28, 1, .5, 1, 0)], items=2)

    def test_metrics_reconstruct_from_released_aggregate_counts(self):
        out = ROOT / "results/open-bandit"
        result = evaluate(load_cells(out / "counts.csv"))
        published = json.loads((out / "metrics.json").read_text())
        self.assertEqual(result, published)
        self.assertAlmostEqual(result["test_random_clicks"],
                               sum(d["random_clicks"] for d in result["daily"]))
