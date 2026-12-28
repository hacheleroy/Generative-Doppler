import unittest
import numpy as np
from flow_residual import (
    contrast,
    noise,
    fit,
    evaluate,
    residuals,
    calibration,
    packets,
    design,
)


class Contrasts(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(42)
        self.r = packets(
            dict(
                x=g.normal(size=(4, 49, 20)),
                cc=g.uniform(0.35, 0.8, (4, 3, 49)),
                vel=g.normal(size=(4, 3, 49, 2)),
                ok=g.random((4, 3, 49)) > 0.3,
            )
        )
        self.cal = calibration(self.r)

    def test_constant(self):
        r = self.r[0]
        x, y, h, e, k = contrast(r, self.cal, "Weighted")
        w = contrast(dict(r, y=r["y"] + [10.0, 27.0]), self.cal, "Weighted")
        np.testing.assert_allclose(w[1], y, atol=1e-10)
        np.testing.assert_allclose(h @ h.T, np.eye(len(h)), atol=1e-10)
        np.testing.assert_allclose(h.T @ h, np.eye(len(e)) - 1 / len(e), atol=1e-10)
        self.assertTrue((np.linalg.eigvalsh((h * e) @ h.T) > 0).all())

    def test_quality(self):
        r = self.r[0]
        a = noise(dict(r, n=np.ones(49)), self.cal)
        b = noise(dict(r, n=np.full(49, 3)), self.cal)
        np.testing.assert_allclose(a, 3 * b)
        # Means do not use quality or test camera displacements.
        x = contrast(r, self.cal, "Weighted")[0]
        q = dict(r, y=-r["y"], low=~r["low"])
        np.testing.assert_allclose(contrast(q, self.cal, "Weighted")[0], x)

    def test_uniform(self):
        c = fit(self.r, self.cal, "Flat", 1.0)
        assert np.all(c == 0)
        rows = list(residuals(self.r, self.cal, "Flat", c))
        v = evaluate(rows, 10.0, 0.5)
        z = np.concatenate(
            [q - q.mean(0) for r in self.r for q in [r["y"][r["n"] > 0]]]
        )
        self.assertAlmostEqual(v["rmse"], np.sqrt((z * z).sum(1).mean()))
        self.assertTrue(np.isfinite(v["nll"]))
