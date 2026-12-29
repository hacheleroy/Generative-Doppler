import json, unittest
import numpy as np
from echo_budget import indices, BUDGETS, paired, iq


class EchoBudget(unittest.TestCase):
    def test_support(self):
        for h in [0, 1]:
            for n in BUDGETS:
                idx = indices(h, n)
                np.testing.assert_array_equal(idx[:, 0], 16 * h + 2 * np.arange(8))
                self.assertEqual(idx.shape, (8, n // 4))
                self.assertTrue(((idx >= 0) & (idx < 32)).all())
                np.testing.assert_array_equal(np.diff(idx), 1 - 2 * h)
        with self.assertRaises(ValueError):
            indices(0, 128)

    def test_replication(self):
        prev = json.loads((iq.OUT / "iq_gain.json").read_text())
        data = json.loads((iq.OUT / "echo_budget.json").read_text())
        self.assertEqual(len(data), 120)
        for r in data:
            self.assertEqual(r["summary"]["count"], 8**6)
            self.assertEqual([u["n"] for u in r["pumps"]], [619, 276, 163])
            if r["echoes"] != 4:
                continue
            base = next(
                q for q in prev if all(q[k] == r[k] for k in ["tag", "mode", "sigma"])
            )
            for a, b in zip(r["folds"], base["folds"]):
                np.testing.assert_allclose(a["shift_sum"], b["shift_sum"], atol=1e-8)
            self.assertAlmostEqual(r["vs4"]["excess"], 0)

    def test_paired(self):
        r = dict(
            n=2, pump=80, start=384, shift_sum=[3, 0], contrast=0, kl=0, valid_diff=0
        )
        self.assertEqual(paired([r], [dict(r, shift_sum=[1, 0])])["excess"], 0.5)
        with self.assertRaises(ValueError):
            paired([r], [dict(r, pump=120)])
