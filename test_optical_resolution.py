import unittest, json
import numpy as np
from optical_resolution import assess, aggregate, select, displacement, iq, SIZES


class Optical(unittest.TestCase):
    def test_translation(self):
        x = np.random.default_rng(42).normal(size=(435, 646))
        for n in SIZES:
            d, ok, _ = displacement(x, np.roll(x, (-3, 4), (0, 1)), n)
            self.assertTrue(ok.all())
            self.assertLess(abs(d - [4, -3]).max(), 0.06)

    def test_splits(self):
        x = np.arange(32.0).reshape(8, 2, 2)
        mask = {n: np.ones((8, 2), bool) for n in SIZES}
        mask[21][2:, 1] = False
        win = ({"a": x}, {61: np.stack([x + 2, x - 2], 1)}, mask)
        self.assertEqual(select(win, 61, True).sum(), 8)
        row = assess(win, 61, "a", np.eye(2), False)
        self.assertAlmostEqual(aggregate([row])["fraction"], 1)
        self.assertAlmostEqual(aggregate([row])["rank"], 1 / 8)
        win[1][61][:, 0] += x * 0.3
        row = assess(win, 61, "a", -np.eye(2), True)
        self.assertAlmostEqual(row["observed"] - row["noise"], row["shared"])
        self.assertLess(aggregate([row])["fraction"], 0)

    def test_common_sites(self):
        rows = json.loads((iq.OUT / "optical_resolution.json").read_text())
        shared = [r for r in rows if r["common"]]
        self.assertEqual(len(shared), 18)
        for r in shared:
            self.assertEqual(r["summary"]["count"], 8**6)
            self.assertEqual(r["summary"]["n"], 426)
            self.assertAlmostEqual(
                r["summary"]["raw"], r["summary"]["reliable"] * r["summary"]["fraction"]
            )
