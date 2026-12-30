import unittest, json
import numpy as np
from scale_budget import iq, PAIRS, TRAIN, TEST, BUDGETS, indices, window, AP


class TestBudget(unittest.TestCase):
    def test_alignment(self):
        attr = {
            (0, k): {ap: np.arange(k, k + 64, 4)[:, None, None] for ap in AP}
            for k in TRAIN + [192] + TEST
        }
        for k in TRAIN + TEST:
            first, half = PAIRS[k]
            for length in BUDGETS:
                idx = indices(half, length)
                self.assertEqual(idx.shape, (8, length // 4))
                self.assertTrue(((idx >= 0) & (idx < 32)).all())
                self.assertTrue(np.all(np.abs(np.diff(idx)) == 1))
                if k in TRAIN:
                    self.assertLess(first + 4 * idx.max() + 3, 384)
                else:
                    self.assertGreaterEqual(first + 4 * idx.min(), 384)
                h = window(attr, {(0, k): ({}, {})}, 0, k, length, "Context")[0][
                    "Smooth"
                ]
                np.testing.assert_array_equal(h[:, 0, 0], k + np.arange(8) * 8)
                if length > 4:
                    np.testing.assert_allclose(
                        h[:, 0, 1], first + 4 * idx[:, 1:].mean(1)
                    )

    def test_replay(self):
        rows = json.loads((iq.OUT / "scale_budget.json").read_text())
        old = json.loads((iq.OUT / "optical_resolution.json").read_text())
        self.assertEqual(len(rows), 180)
        for r in rows:
            summary = r["summary"]
            self.assertEqual(summary["n"], 426)
            self.assertEqual(summary["count"], 8**6)
            self.assertEqual(summary["coupled_count"], 8**3)
            ref = next(
                q
                for q in old
                if q["common"]
                and all(q[k] == r[k] for k in ["size", "ap", "strict_train"])
            )
            self.assertAlmostEqual(summary["null"], ref["summary"]["null"])
            if r["length"] == 4:
                self.assertAlmostEqual(summary["fraction"], ref["summary"]["fraction"])
            if r["mode"] == "Context" and r["length"] > 4:
                for f in r["folds"]:
                    self.assertAlmostEqual(f["skill"][0], f["context"][0])
