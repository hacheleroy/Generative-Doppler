import unittest
import numpy as np
import torch
from prefix_adapter import descriptors, crps, apply, mass, logits, train_adapter
from spread_control import variants


class Prefix(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(311)
        self.x = g.normal(size=(1875, 4)) + 1j * g.normal(size=(1875, 4))
        self.s = g.dirichlet(np.ones(27), size=(80, 32))

    def test_only_contemporary_prefix(self):
        with self.assertRaises(ValueError):
            descriptors(np.ones((1875, 5)))
        f = descriptors(self.x)
        self.x[1::3] = 5
        np.testing.assert_allclose(f[::3], descriptors(self.x)[::3], atol=1e-10)

    def test_phase_gain_invariance(self):
        np.testing.assert_allclose(
            descriptors(self.x), descriptors(self.x * (-5 + 2j)), atol=1e-10
        )

    def test_sorted_crps(self):
        x = torch.tensor(np.sort(mass(self.s), 1))
        y = x[:, 2]
        brute = (x - y[:, None]).abs().mean() - 0.5 * (
            x[:, :, None] - x[:, None, :]
        ).abs().mean()
        torch.testing.assert_close(crps(x, y), brute)

    def test_logit_and_probability(self):
        f = descriptors(self.x)[:80]
        v = train_adapter(f, logits(self.s), mass(self.s[:, 4]), 6)
        for tag, pars in variants(v).items():
            p = apply(f, self.s, pars)
            np.testing.assert_allclose(p.sum(-1), 1)
            np.testing.assert_allclose(
                p[:, :, 0] / p[:, :, 1], self.s[:, :, 0] / self.s[:, :, 1]
            )
            if tag == "Shift":
                np.testing.assert_allclose(logits(self.s).std(1), logits(p).std(1))
