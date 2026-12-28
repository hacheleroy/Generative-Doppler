import unittest
import numpy as np
import torch
from latent_regime import patch, inputs, loss, Model, adjust


class Latent(unittest.TestCase):
    def test_four(self):
        a = np.ones((49, 9, 2, 4), dtype=complex)
        with self.assertRaises(ValueError):
            patch(a[..., :3])
        x, g = inputs([a])
        self.assertEqual(x.shape, (1, 49, 20))
        self.assertEqual(g.shape, (1, 36))
        np.testing.assert_allclose(patch(a), patch(a * (2 + 3j)))

    def test_mask(self):
        x = torch.zeros((1, 4, 20))
        g = torch.ones((1, 36))
        m, S, z = Model()(x, g)
        self.assertTrue((torch.linalg.eigvalsh(S) > 0).all())
        y = torch.zeros_like(m)
        mask = torch.ones_like(m, dtype=torch.bool)
        mask[..., 2:] = False
        a = loss(m, S, y, mask)
        y[..., 2:] = 1.0e3
        torch.testing.assert_close(a, loss(m, S, y, mask))
        a.backward()

    def test_clamp(self):
        net = Model()
        x = torch.zeros((1, 4, 20))
        g = torch.ones((1, 36))
        torch.testing.assert_close(net(x, g, False), net(x, -g, False))

    def test_adjust(self):
        y = np.arange(20.0).reshape(-1, 2)
        b, S = adjust(y, y + np.array([3.0, -4.0]))
        np.testing.assert_allclose(b, [3.0, -4.0])
        np.testing.assert_allclose(S, 0)
