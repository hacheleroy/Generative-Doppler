import unittest
import numpy as np
from packet_process import (
    fit,
    draw,
    single,
    calibration,
    spatial,
    temporal,
    matrices,
    design,
)


class GaussianPackets(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(42)
        self.data = [
            dict(
                n=g.integers(0, 4, 49),
                x=g.normal(size=(49, 20)),
                y=g.normal(size=(49, 2)) * 20,
                low=np.zeros(49, dtype=bool),
                ss=np.ones((49, 2)),
            )
            for _ in range(4)
        ]
        self.cal = calibration(self.data)

    def test_covariance(self):
        self.assertTrue(np.allclose(temporal(0.0, 4), np.eye(4)))
        q = np.kron(temporal(0.98, 4), spatial(0.95))
        self.assertGreater(np.linalg.eigvalsh(q).min(), 0.0)
        np.testing.assert_allclose(q[49:98, :49], 0.98 * q[:49, :49])

    def test_evidence(self):
        par, coef, V = fit([self.data], self.cal, "Space", [0.5])
        x, y, h, e = matrices(self.data, self.cal, "Space")
        cov = (
            par["sigma"] ** 2
            * (
                h @ np.kron(temporal(0.5, 4), spatial(par["rho"])) @ h.T
                + x @ x.T / par["reg"]
            )
            + e
        )
        val = np.linalg.slogdet(cov)[1] + 0.5 * np.trace(y.T @ np.linalg.solve(cov, y))
        self.assertAlmostEqual(val, par["objective"], places=6)

    def test_four_only(self):
        sol = fit([self.data], self.cal, "Local", [0.5])
        x = self.data[0]["x"]
        m, c = single(x, self.cal, "Local", sol)
        self.assertTrue(np.linalg.eigvalsh(c).min() > 0)
        with self.assertRaises(ValueError):
            single(np.stack([x, x]), self.cal, "Local", sol)
        d = draw(x, self.cal, "Local", sol, 256, np.random.default_rng(126))
        np.testing.assert_allclose(d.mean(1), 0.0, atol=1.0e-10)
        self.assertGreater(d.std(), 0.0)
