import unittest
import torch
from conditional_iq import covariance, energy, Scales, synth, test_features as encode


class Conditional(unittest.TestCase):
    def test_invariance(self):
        u = torch.randn(8, 9, 2, 4, dtype=torch.cfloat)
        torch.testing.assert_close(covariance(u), covariance(u * (0.4 + 3j)))
        with self.assertRaises(ValueError):
            encode(u[..., :3], torch.zeros(8))

    def test_energy(self):
        a, b, c = torch.randn(3, 10, 128)
        self.assertTrue((energy(a, b, c) >= -1.0e-6).all())
        torch.testing.assert_close(energy(a, a, a), torch.zeros(10))

    def test_gradient(self):
        torch.manual_seed(560)
        v = 30 * torch.randn(16, 2)
        net = Scales("Conditional")
        torch.testing.assert_close(net(v), torch.ones(16, 5))
        x = covariance(synth(net, v, torch.zeros(16)))
        x.square().mean().backward()
        g = net.net[-1].weight.grad
        self.assertTrue(torch.isfinite(g).all() and g.abs().sum() > 0)
