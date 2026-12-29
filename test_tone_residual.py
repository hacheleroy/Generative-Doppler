import unittest
import torch
from tone_residual import descriptors, draw, law, apply
from probe_velocity import profile


class Tone(unittest.TestCase):
    def test_matched_tone(self):
        u = torch.randn(11, 9, 2, 4, dtype=torch.cfloat)
        F = torch.eye(2).expand(11, 2, 2)
        x, m = descriptors(u, F)
        torch.testing.assert_close(m, profile(u))
        self.assertTrue(((x[:, -2:] >= 0) & (x[:, -2:] <= 1.00001)).all())
        a, b = descriptors(2j * u + 5, F)
        torch.testing.assert_close(a, x, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b, m)

    def test_draw(self):
        torch.manual_seed(59)
        w = torch.zeros(1, 1, dtype=torch.double)
        m = torch.ones(1, 1, 2, dtype=torch.double)
        s = torch.tensor([[[1.0, 0.2]]], dtype=torch.double)
        F = torch.tensor([[[2.0, -3.0], [-2.0, -3.0]]], dtype=torch.double)
        v = draw((w, m, s), F, 30000)
        B = torch.linalg.inv(F[0])
        torch.testing.assert_close(v.mean(1), apply(B, m[:, 0]), atol=0.006, rtol=0.01)
        torch.testing.assert_close(
            torch.cov(v[0].T),
            B @ torch.diag(s[0, 0].square()) @ B.T,
            rtol=0.04,
            atol=0.001,
        )

    def test_zero_offset(self):
        class Zero(torch.nn.Module):
            def forward(self, x):
                return (
                    torch.zeros(len(x), 1),
                    torch.zeros(len(x), 1, 2),
                    torch.ones(len(x), 1, 2) * 50.0,
                )

        u = torch.randn(7, 9, 2, 4, dtype=torch.cfloat)
        batch = (u, torch.zeros(7, 2), torch.eye(2).expand(7, 2, 2))
        a = law([], "Tone", batch, torch.ones(2))
        b = law([Zero()], "Residual", batch, None)
        for t, r in zip(a, b):
            torch.testing.assert_close(t, r)

    def test_gate(self):
        from tone_residual import combine_laws

        a = torch.zeros(3, 2).log_softmax(1)
        b = torch.zeros(3, 1)
        g = torch.tensor([[0.0], [0.25], [1.0]])
        w, _, _ = combine_laws((a, a, a), (b, b, b), g)
        torch.testing.assert_close(w.exp().sum(1), torch.ones(3))
        torch.testing.assert_close(w.exp()[:, :2].sum(1, keepdim=True), g)
