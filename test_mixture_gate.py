import unittest
import numpy as np
from mixture_gate import single, fit_gate, mixture, train_gate, evaluate


class Transfer(unittest.TestCase):
    def test_density(self):
        r = np.array([-900.0, -1, 0.0, 2.0, 900.0])
        self.assertTrue(np.isfinite(mixture(r, 300.0)).all())
        np.testing.assert_allclose(
            np.exp(mixture(r[1:4], 0)), 0.5 + 0.5 * np.exp(r[1:4])
        )

    def test_selection(self):
        t = np.repeat([-1.0, 1.0], 100)
        w = fit_gate(np.column_stack((np.ones(200), t)), 2 * t)
        self.assertGreater(w[1], 0.5)

    def test_frozen(self):
        rng = np.random.default_rng(23)
        y = rng.normal(size=(300, 32)) + 1j * rng.normal(size=(300, 32))
        a, b, c = np.split(y, 3)
        train = [single(a), single(b)]
        G = np.ones((1, 1))
        model = train_gate(train, G)
        before = evaluate(train, single(c), G, model)
        c[:, 4:] = c[:, 4:][:, ::-1]
        after = evaluate(train, single(c), G, model)
        self.assertEqual(before["weight_range"], after["weight_range"])
        self.assertEqual(before["mean_weight"], after["mean_weight"])
        self.assertNotAlmostEqual(before["soft"], after["soft"])
