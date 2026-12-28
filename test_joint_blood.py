import unittest
from joint_blood import *


class Density(unittest.TestCase):
    def test_log_density(self):
        torch.manual_seed(12)
        p = params(torch.randn(5, 112, dtype=torch.double) * 0.4)
        w, m, v, f = p
        y = torch.randn(5, 9, dtype=torch.double)
        cov = torch.diag_embed(v) + f[..., None] * f[..., None, :]
        for j in [0, 1]:
            dist = torch.distributions.MultivariateNormal(
                m[:, :, j:], cov[:, :, j:, j:]
            )
            ref = (w + dist.log_prob(y[:, None, j:])).logsumexp(1)
            torch.testing.assert_close(logprob(p, y, j), ref)

    def test_sampler(self):
        g = torch.Generator().manual_seed(74)
        p = params(torch.randn(1, 112, generator=g) * 0.4)
        w, m, v, f = p
        z = draw(p, 30000, g)
        self.assertEqual(z.shape, (1, 30000, 9))
        torch.testing.assert_close(
            z.mean(1), (w.exp()[..., None] * m).sum(1), atol=0.03, rtol=0
        )
        ref = (w.exp() * (m[:, :, 0] * m[:, :, 1] + f[:, :, 0] * f[:, :, 1])).sum()
        self.assertAlmostEqual(
            float((z[:, :, 0] * z[:, :, 1]).mean()), float(ref), delta=0.04
        )

    def test_no_target_leak(self):
        g = np.random.default_rng(16)
        x = g.normal(size=(11, 9, 4)) + 1j * g.normal(size=(11, 9, 4))
        a, y, ref, base = encode(x, x[:, 4], 0.01)
        torch.testing.assert_close(a, encode(x, 0 * x[:, 4], -0.2)[0])
        np.testing.assert_allclose(
            2 * (y[:, 1:5].numpy() + 1j * y[:, 5:].numpy()) / ref, x[:, 4], atol=1e-6
        )
