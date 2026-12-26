import unittest
import numpy as np
from coherence_transfer import learn, coherence, apply, score, means


class ConditionalCalibration(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(714)
        self.x = g.normal(size=(99, 4)) + 1j * g.normal(size=(99, 4))
        self.s = g.dirichlet(np.ones(27), size=(99, 96))
        self.c = coherence(self.x)
        self.par = learn(self.c, g.uniform(0.5, 1.2, 99))

    def test_no_tail(self):
        with self.assertRaises(ValueError):
            coherence(np.ones((99, 32)))
        np.testing.assert_allclose(coherence(self.x * (3 + 4j)), self.c)
        self.assertTrue((self.c <= 1.0000001).all())

    def test_tertiles(self):
        j, p = apply(self.s, self.x, self.par)
        self.assertEqual(np.bincount(j).tolist(), [33] * 3)
        for s in p.values():
            np.testing.assert_allclose(s.sum(-1), 1)

    def test_constant(self):
        par = learn(np.ones(99), np.full(99, 1.0))
        j, p = apply(self.s, self.x, par)
        np.testing.assert_allclose(p["Stratified"], self.s)

    def test_groups(self):
        j, p = apply(self.s, self.x, self.par)
        scores = score(p["Pooled"], self.s[:, 0], j)
        self.assertAlmostEqual(np.mean(scores["coverage_by_group"]), scores["coverage"])
        self.assertGreaterEqual(
            scores["worst_gap90"] + 1e-12, abs(scores["coverage"] - 0.9)
        )
