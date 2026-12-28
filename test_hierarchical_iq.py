import unittest
from hierarchical_iq import *


class Hierarchy(unittest.TestCase):
    def setUp(self):
        self.g = np.random.default_rng(413)
        self.G = np.array([[2, -13], [0, -13]])
        self.b = kernels(self.G)
        self.x = self.g.normal(size=(625, 2, 4)) + 1j * self.g.normal(size=(625, 2, 4))

    def test_scale_and_density(self):
        ll = evidence(self.x[:1], self.b)
        np.testing.assert_allclose(
            evidence(self.x[:1] * 2, self.b), ll - 8 * np.log(4), atol=1.0e-6
        )
        for tag in METHODS:
            p = weights(
                np.zeros((625, *ll.shape[1:])), np.ones_like(ll[0, :, :, 0]), tag
            )
            np.testing.assert_allclose(p.sum((1, 2, 3)), 1.0)

    def test_edge(self):
        self.assertEqual(
            neighborhood(np.arange(625))[0],
            np.arange(625).reshape(25, 25)[:3, :3].sum(),
        )
        with self.assertRaises(AssertionError):
            evidence(np.zeros((10, 2, 5)), self.b)

    def test_sampler(self):
        p = np.ones((len(T), len(V)))
        t, v, b = sample_blood(self.x, self.b, p, 4, 20000, self.g)
        e, y = infer(self.x, self.b, p)
        se = b.std(0) / np.sqrt(len(b))
        self.assertLess(float((abs(b.mean(0) - y[4]) / se).max()), 4.0)
        np.testing.assert_allclose(v.mean(0), e["Learned"][0][4], atol=0.05)
