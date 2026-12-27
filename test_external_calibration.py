import unittest
import numpy as np
import torch
from external_calibration import penalty, joint
from prefix_adapter import apply, logits, mass


class External(unittest.TestCase):
    def test_penalty_by_source(self):
        p = torch.linspace(0, 1, 96).expand(40, -1)
        y = torch.cat([torch.full((20,), 0.5), torch.zeros(20)])
        self.assertGreater(penalty(p, y, 2), penalty(p, y, 1))
        self.assertAlmostEqual(
            float(penalty(p, y, 2)), float(penalty(p, y.flip(0), 2)), places=6
        )

    def test_joint_draws(self):
        g = np.random.default_rng(31)
        s = g.dirichlet(np.ones(27), size=(90, 96))
        f = g.normal(size=(90, 6))
        par = joint(f, logits(s), mass(s[:, 0]))
        out = apply(f, s, par)
        np.testing.assert_allclose(out.sum(-1), 1)
        np.testing.assert_allclose(out[:, :, 0] / out[:, :, 1], s[:, :, 0] / s[:, :, 1])
