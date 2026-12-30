import unittest
import torch
from separated_echo import Separation, features, predict, prepare_batch, TAGS
import numpy as np


class TestSeparation(unittest.TestCase):
    def test_four_only(self):
        x = np.ones((49, 9, 2, 8), complex)

        def batch():
            return prepare_batch(
                x, np.zeros((49, 2, 2)), np.zeros((49, 2)), np.ones(49, bool)
            )

        a = batch()
        x[..., 4:] *= 30
        b = batch()
        torch.testing.assert_close(a[0][:, :, :12], b[0][:, :, :12])
        with self.assertRaises(ValueError):
            features(a[0], a[2])

    def test_conditional_covariance(self):
        x = torch.randn(3, 2, 12, 3, dtype=torch.cfloat)
        F = torch.tensor([[[0.04, -0.11], [0.02, -0.12]]] * 3)
        for tag in TAGS:
            m = Separation(tag)
            parts = m(x, F, torch.zeros(3, 2))
            t, b, c, v = predict(parts, x)
            self.assertTrue((torch.linalg.eigvalsh(c) > 0).all())
            k = sum(parts[:3])
            torch.testing.assert_close(
                t + b, k[:, :, 12:, :12] @ torch.linalg.solve(k[:, :, :12, :12], x)
            )
            if tag == "Slow":
                self.assertEqual(float(b.abs().max().detach()), 0)
