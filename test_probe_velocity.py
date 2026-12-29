import unittest
import torch
from probe_velocity import profile, project, apply, invariant, encoding


class Probe(unittest.TestCase):
    def test_invariance(self):
        torch.manual_seed(0)
        u = torch.randn(6, 9, 2, 4, dtype=torch.cfloat)
        v = u * torch.tensor([2 + 1j, -0.2j])[None, None, :, None] + torch.randn(
            6, 9, 2, 1, dtype=torch.cfloat
        )
        torch.testing.assert_close(invariant(u), invariant(v), atol=1e-6, rtol=1e-5)
        with self.assertRaises(ValueError):
            invariant(u[..., 1:])

    def test_profile(self):
        F = torch.tensor([[[0.002, -0.013], [-0.002, -0.013]]])
        v = torch.tensor([[425.0, -12.0]])
        p = apply(F, v)
        u = (1j * p[:, None, :, None] * torch.arange(4)).exp().expand(
            -1, 9, -1, -1
        ) + 3.0
        torch.testing.assert_close(profile(u), p, rtol=0.0, atol=0.013)
        self.assertEqual(encoding(invariant(u), F).shape, (1, 70))

    def test_marginal(self):
        torch.manual_seed(1)
        F = torch.tensor(
            [[[1.0, -2.0], [-1.0, -2.0]], [[0.5, -1.0], [1.0, 1.0]]], dtype=torch.double
        )
        m = torch.randn(2, 7, 2, dtype=torch.double)
        sd = torch.rand_like(m)
        _, mu, s = project((None, m, sd), F)
        torch.testing.assert_close(mu @ F.mT, m)
        A = torch.linalg.inv(F)[:, None]
        torch.testing.assert_close(
            s.square(),
            (A @ torch.diag_embed(sd.square()) @ A.mT).diagonal(dim1=-1, dim2=-2),
        )
