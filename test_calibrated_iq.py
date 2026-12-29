import unittest
import torch
from calibrated_iq import moments, target, simulate


class Calibrate(unittest.TestCase):
    def test_gain(self):
        u = torch.randn(16, 9, 2, 4, dtype=torch.cfloat)
        torch.testing.assert_close(moments(u), moments(u * (1 + 4j)))
        self.assertEqual(len(moments(u)), 74)

    def test_split(self):
        stats = {
            80: torch.tensor(1.0),
            120: torch.tensor(7.0),
            160: torch.tensor(float("nan")),
        }
        self.assertEqual(float(target(stats, 160)), 4)

    def test_gradient(self):
        torch.manual_seed(54)
        z = torch.zeros(5, requires_grad=True)
        u, F, y = simulate(32, z, torch.tensor([-0.2]))
        moments(u).square().sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue((z.grad.abs() > 1.0e-9).all())
