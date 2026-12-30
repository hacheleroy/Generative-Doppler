import unittest
import json
import numpy as np
from pulse_design import TIMES, iq, select, acoustic, features, pool


class PulseTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(np.unique(TIMES, axis=0).shape, (455, 4))
        self.assertTrue(np.all(np.diff(TIMES) > 0))
        self.assertTrue(np.all(TIMES[:, -1] == 15))

    def test_only_selected_echoes(self):
        rng = np.random.default_rng(42)
        v = rng.normal(size=(11, 9, 2, 20)) + 1j * rng.normal(size=(11, 9, 2, 20))
        idx = TIMES[[5]]

        def stats():
            g, c, pos, _ = pool(
                [(v, np.zeros((11, 2)), np.zeros((11, 2)), np.ones(11, bool))]
            )
            return acoustic(g, g, idx), features(c, pos, idx)

        a, b = stats()
        v[..., np.setdiff1d(np.arange(16), idx)] *= 1000
        x, y = stats()
        np.testing.assert_allclose(a, x)
        np.testing.assert_allclose(b, y)

    def test_source_selection(self):
        data = json.loads((iq.OUT / "pulse_design.json").read_text())
        self.assertEqual(sum(r["n"] for r in data["rows"]), 417)
        for r in data["rows"]:
            cv = np.asarray(r["cv"])
            self.assertEqual(r["choice"], select(cv))
            self.assertEqual(
                r["choice"]["Joint"], (cv[:, 0] + 0.01 * cv[:, 1]).argmin()
            )
