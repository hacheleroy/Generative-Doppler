import unittest
import numpy as np
from optical_bias import Bias, project, statistics, transfer


class Optical(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(42)
        self.F = np.tile(np.diag([0.01, 0.04]), (40, 1, 1))
        self.v = self.g.normal(size=(40, 2))
        self.f = self.g.normal(size=(40, 8))

    def test_shift(self):
        z = project(self.F, self.v) + [0.1, -0.05]
        model = Bias([(self.F, z, self.f, self.v)])
        for tag in ["Offset", "Phase", "Conditional"]:
            np.testing.assert_allclose(
                model.correct(self.F, z, self.f)[tag], self.v, atol=1e-10
            )

    def test_shape(self):
        with self.assertRaises(ValueError):
            statistics(np.ones((10, 9, 2, 4)))

    def test_unused_frames(self):
        net = Bias([(self.F, self.g.normal(size=(40, 2)), self.f, self.v)])
        u = self.g.normal(size=(625, 2, 96)) + 1j * self.g.normal(size=(625, 2, 96))
        first = transfer(net, u, self.F[0])
        u[..., 68:80] = 0
        u[..., 84:] = 0
        second = transfer(net, u, self.F[0])
        for a, b in zip(first, second):
            for k in a:
                for x, y in zip(a[k], b[k]):
                    np.testing.assert_allclose(x, y)
