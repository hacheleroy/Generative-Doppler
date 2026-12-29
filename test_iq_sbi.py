import unittest
import torch
from iq_sbi import (
    matrix,
    instrument,
    random_inputs,
    simulate,
    features,
    Posterior,
    logprob,
)


class SBI(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(540)

    def test_derivative(self):
        p = instrument(2, "random").double()
        theta = torch.tensor([-0.2, 0.08], dtype=torch.double)
        latent = random_inputs(2)
        latent = tuple(a.cdouble() if a.is_complex() else a.double() for a in latent)
        v = torch.randn(2, 2, dtype=torch.double, requires_grad=True)
        g = torch.randn(2, 2, 2, dtype=torch.double, requires_grad=True)

        def f(a, b):
            y = simulate(a, b, p, theta, latent)
            return y.real.sum() + 0.4 * y.imag.sum()

        self.assertTrue(torch.autograd.gradcheck(f, (v, g), atol=1.0e-5))

    def test_static(self):
        p = instrument(3, "fixed").clone()
        p[:, 7:] = 0
        y = simulate(
            torch.zeros(3, 2), torch.zeros(3, 2, 2), p, torch.zeros(3), random_inputs(3)
        )
        torch.testing.assert_close(y, y[..., :1].expand_as(y))
        with self.assertRaises(ValueError):
            features(y[..., :3], matrix(p, torch.zeros(3)))

    def test_density(self):
        x = torch.randn(8, 40)
        w, m, s = Posterior(x)(x)
        torch.testing.assert_close(w.exp().sum(1), torch.ones(8))
        y = torch.randn(8, 2)
        law = torch.distributions
        d = law.MixtureSameFamily(
            law.Categorical(logits=w), law.Independent(law.Normal(m, s), 1)
        )
        torch.testing.assert_close(d.log_prob(y), logprob(w, m, s, y))
