import unittest
import numpy as np
from local_mix import experts, learn, phantom, TUBES
import torch


class Mixing(unittest.TestCase):
    def test_scale_phase(self):
        g = np.random.default_rng(42)
        x = g.normal(size=(8, 9, 4)) + 1j * g.normal(size=(8, 9, 4))
        pair = [learn(None, 1, 0)]
        a, p, q, _ = experts(pair, x)
        b, r, s, _ = experts(pair, x * 3j)
        torch.testing.assert_close(a, b)
        np.testing.assert_allclose(r, p * 3j, atol=2e-6)
        np.testing.assert_allclose(s, q * 3j, atol=2e-6)

    def test_paired_centers(self):
        g = np.random.default_rng(66)
        test = {(t, 0): g.normal(size=(12, 9, 4)) for t in TUBES}
        rows = phantom([learn(None, 9, 0)], lambda x: torch.zeros(len(x), 1), test)
        for i in range(0, len(rows), 3):
            for r in rows[i : i + 3]:
                self.assertAlmostEqual(r["nmse"]["Adaptive"], rows[i]["nmse"]["Pixel"])
