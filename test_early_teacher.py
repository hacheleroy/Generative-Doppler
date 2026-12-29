import unittest
import numpy as np
import torch
from early_teacher import predict, physical, teacher, fit_pairs


class Early(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(62)
        self.y = r.normal(size=(625, 2, 96)) + 1j * r.normal(size=(625, 2, 96))
        self.F = np.eye(2) * 0.01

    def test_disjoint_halves(self):
        a, b = self.y[..., :32], self.y[..., 32:64]
        ids, _ = teacher(a, self.F)
        seen = []

        def record(u, f):
            seen.append(u)
            return physical(u, f)

        x, y = fit_pairs(self.y[..., :64], self.F, record)
        self.assertEqual(len(x), 1280)
        grid = (ids // 23 + 1) * 25 + ids % 23 + 1
        np.testing.assert_array_equal(seen[0][:80, 4], b[grid, :, :4])
        self.assertEqual(len(seen), 2)
        with self.assertRaises(ValueError):
            fit_pairs(self.y, self.F, record)

    def test_only_four(self):
        altered = self.y.copy()
        altered[..., 68:80] = 0
        altered[..., 84:] = 0
        for p, q in zip(
            predict(self.y, self.F, physical), predict(altered, self.F, physical)
        ):
            for k in p:
                torch.testing.assert_close(p[k], q[k])
        with self.assertRaises(ValueError):
            physical(self.y, self.F)

    def test_physical_invariance(self):
        u = self.y[:36, :, :4].reshape(4, 9, 2, 4)
        torch.testing.assert_close(physical(u, self.F), physical(2j * u + 5, self.F))
