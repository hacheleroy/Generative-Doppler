import unittest
import torch
import numpy as np
from missing_iq import Echo, normalize, score, kernel, condition


class Missing(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(33)
        self.model = Echo(True)
        self.x = torch.randn(3, 9, 2, 8, dtype=torch.cdouble)

    def test_mask(self):
        x = normalize(self.x)
        self.x[..., 4:] += 10
        y = normalize(self.x)
        self.assertTrue(torch.equal(x[..., :4], y[..., :4]))
        a, _, _, f = score(self.model, x)
        b, _, _, g = score(self.model, y)
        self.assertTrue(torch.equal(f, g))
        self.assertFalse(torch.allclose(a, b))
        with self.assertRaises(ValueError):
            self.model(y)

    def test_condition(self):
        x = normalize(self.x)
        k, f, b, t = self.model(x[..., :4])
        for h in (b, t, k - b - t):
            self.assertTrue(torch.all(torch.linalg.eigvalsh(h) > 0))
        m, c = condition(k, x[..., :4])
        gain = k[:, 4:, :4] @ torch.linalg.inv(k[:, :4, :4])
        torch.testing.assert_close(m, gain @ x[..., :4].transpose(1, 2))
        torch.testing.assert_close(c, torch.linalg.inv(torch.linalg.inv(k)[:, 4:, 4:]))
        score(self.model, x)[0].mean().backward()
        self.assertTrue(
            all(torch.isfinite(p.grad).all() for p in self.model.parameters())
        )

    def test_direction(self):
        p = torch.ones(1, dtype=torch.double)
        k = kernel(p, p * 0.3, p * 0.2)
        m, _ = condition(k, torch.ones((1, 9, 4), dtype=torch.cdouble))
        np.testing.assert_allclose(
            m[0, :, 0].numpy(), np.exp((0.3j - 0.2) * np.arange(1, 5)), atol=1e-10
        )

    def test_draw(self):
        from missing_iq import draw_components

        x = normalize(self.x)[..., :4]
        draws = draw_components(self.model, x, 8)
        torch.testing.assert_close(
            draws.sum(2)[:, :, :4], x.transpose(1, 2).expand(8, -1, -1, -1)
        )
        self.assertGreater(draws.sum(2)[:, :, 4:].std(0).mean().item(), 0.01)
