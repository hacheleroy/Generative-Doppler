import numpy as np
import unittest
from regional import block, learn, evaluate, top, gain, utility, stack, fit


class Regions(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4332)
        self.y = rng.normal(size=(125, 4, 96)) + 1j * rng.normal(size=(125, 4, 96))
        self.g = np.array([[2.0, -12], [0, -12], [0, -12], [-2, -12]])
        self.a, self.b, self.c = [
            block(self.y, self.g, i, slice(None)) for i in [0, 32, 64]
        ]

    def test_leakage(self):
        f, _ = learn(self.a, self.b, self.g)
        self.y[:, :, 68:] *= np.arange(28)
        test = block(self.y, self.g, 64, slice(None))
        np.testing.assert_array_equal(f(test[-1]), f(self.c[-1]))
        self.assertEqual(top(f(test[-1])).sum(), 42)

    def test_likelihood(self):
        data = stack(self.a, self.b)
        base = fit(data[:3], self.g)[0](self.c[:3], np.ones(125, bool))
        self.assertAlmostEqual(
            gain(utility(data, self.c, self.g), base["alpha"]).mean(), base["aligned"]
        )

    def test_masks(self):
        records = [
            evaluate([self.a, self.b], self.c, self.g, top(np.arange(125) * k))
            for k in [1, -1]
        ]
        self.assertEqual(records[0]["mask"], records[1]["mask"])
        self.assertEqual(records[0]["selective"], records[1]["selective"])
        self.assertAlmostEqual(
            records[0]["selective"], records[0]["selected"] * 42 / 125
        )
