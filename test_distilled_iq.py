import unittest
from unittest.mock import patch
import numpy as np
import torch
import distilled_iq as d


class TestDistillation(unittest.TestCase):
    def test_isolation(self):
        rng = np.random.default_rng(42)
        shape = (49, 9, 2, 64)
        u = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        for j in range(16):
            a, b = d.example(u, j)
            v = u.copy()
            v[..., : 4 * j] = 0
            v[..., 4 * j + 4 :] = 0
            x, y = d.example(v, j)
            np.testing.assert_array_equal(x, a)
            self.assertFalse(np.allclose(y, b))
        for n in (3, 5, 16, 64):
            with self.assertRaises(ValueError):
                d.short(u[..., :n])

    def test_forward_kl(self):
        m = torch.ones(5, 2, dtype=torch.float64)
        v = m * 2
        self.assertEqual(d.distillation(m, v, m, v).item(), 0)
        self.assertAlmostEqual(
            d.distillation(m, v, 0 * m, 2 * v).item(), 1.5 - np.log(2)
        )

    def test_crossfit(self):
        rows = [dict(window=i, long=np.full((49, 2), i)) for i in [64, 0, 0, 64]]

        def teacher(train, tag):
            self.assertEqual(tag, "Teacher")
            w = {r["window"] for r in train}
            self.assertEqual(len(w), 1)

            def predict(x):
                self.assertTrue(np.all(x == 64 - next(iter(w))))
                return x, x + 1

            return predict

        with patch.object(d, "fit", teacher):
            m, v = d.crossfit(rows, "Teacher")
            np.testing.assert_array_equal(m, d.stack(rows, "Teacher"))
            np.testing.assert_array_equal(v, m + 1)
