import unittest
import torch
from local_confidence import features, fit_gate, gate, HOLDOUT


class Confidence(unittest.TestCase):
    def test_features(self):
        torch.manual_seed(7)
        u = torch.randn(8, 9, 2, 4, dtype=torch.cfloat)
        F = torch.eye(2).repeat(8, 1, 1)
        x = features(u, F)
        torch.testing.assert_close(x, features(2j * u + 1, F), atol=2e-6, rtol=2e-6)
        with self.assertRaises((ValueError, RuntimeError)):
            features(u[..., :3], F)

    def test_known_expert(self):
        x = torch.tensor([[-1.0], [1.0]], dtype=torch.double).repeat(30, 1)
        a = x[:, 0] * 4
        w = gate(fit_gate(x, a, -a), x)
        self.assertTrue(((w > 0.5) == (x > 0)).all())
        const = gate(fit_gate(x[:, :0], a, -a), x)
        torch.testing.assert_close(const, 0.5 * torch.ones_like(w))

    def test_holdout(self):
        self.assertFalse(set(HOLDOUT) & {"Acq0", "Acq1"})
        self.assertEqual(len(set(HOLDOUT)), 4)
