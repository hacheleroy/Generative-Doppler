import unittest, itertools
import numpy as np
from echo_information import (
    context,
    smooth,
    simulate,
    PHASE,
    PERIOD,
    CARRIER,
    SPEED,
    DT,
)


class Information(unittest.TestCase):
    def test_enumerated_smoother(self):
        ll = np.array([[1.0, -2.0, 0.5], [-3.0, 2.0, 0.3], [0.0, -0.1, -0.5]])
        for keep in [0.0, 0.8, 1.0]:
            p = np.zeros_like(ll)
            for i, j, k in itertools.product(range(3), repeat=3):
                w = (
                    np.exp(ll[0, i] + ll[1, j] + ll[2, k])
                    * ((1 - keep) / 3 + keep * (i == j))
                    * ((1 - keep) / 3 + keep * (j == k))
                )
                p[0, i] += w
                p[1, j] += w
                p[2, k] += w
            np.testing.assert_allclose(smooth(ll, keep), p / p.sum(1, keepdims=True))

    def test_no_memory(self):
        q = simulate(0.6, 0.0, 89, 64)
        self.assertAlmostEqual(q[64]["bits"], q[4]["bits"])
        self.assertAlmostEqual(simulate(0.0, 1.0, 89, 64)[64]["bits"], 0.0)

    def test_period(self):
        delta = (
            2
            * np.pi
            * CARRIER
            * DT
            * (PERIOD / 1000)
            * (1 + np.cos(np.deg2rad(10)))
            / SPEED
        )
        np.testing.assert_allclose(
            np.exp(1j * PHASE), np.exp(1j * (PHASE + delta)), atol=1.0e-12
        )

    def test_context_isolation(self):
        g = np.random.default_rng(4)
        u = g.normal(size=(49, 9, 2, 64)) + 1j * g.normal(size=(49, 9, 2, 64))
        v = u.copy()
        v[..., 4:] = 0
        np.testing.assert_array_equal(context(u, 4)[0], context(v, 4)[0])
        self.assertFalse(np.allclose(context(u, 64)[0], context(v, 64)[0]))
