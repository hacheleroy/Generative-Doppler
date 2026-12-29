import unittest
import numpy as np
from transfer_trust import velocity, descriptors, observe, Trust, distill


class Transfer(unittest.TestCase):
    def setUp(self):
        self.r = np.random.default_rng(411)
        self.F = np.array([[0.01, 0.03], [-0.012, 0.03]])
        self.v = self.r.normal(size=(40, 3, 2))
        self.co = self.r.random((40, 3, 2))
        self.x = descriptors(self.v, self.co)

    def net(self):
        return Trust(
            {
                i: (
                    self.r.normal(size=self.v.shape),
                    descriptors(
                        self.r.normal(size=self.v.shape), self.r.random(self.co.shape)
                    ),
                    self.r.normal(size=(40, 2)),
                )
                for i in range(3)
            }
        )

    def test_instrument(self):
        for f in (self.F, self.F * self.r.uniform(0.5, 1.4, (40, 1, 1))):
            ph = self.v @ f.swapaxes(-1, -2)
            np.testing.assert_allclose(velocity(ph, f), self.v, atol=1.0e-12)
        u = self.r.normal(size=(40, 9, 2, 32)) + 1j * self.r.normal(size=(40, 9, 2, 32))
        for a, b in zip(
            observe(u, self.F), observe(u * np.array([3j, 0.25])[:, None], self.F)
        ):
            np.testing.assert_allclose(a, b, atol=1.0e-8)

    def test_equivariance(self):
        net = self.net()
        q = np.array([[0, 1.0], [-1.0, 0]])
        v = self.v @ q * 2
        x = descriptors(v, self.co[..., ::-1])
        np.testing.assert_allclose(x, self.x, atol=1.0e-12)
        a, p, w = net.predict(self.v, self.x)
        b, p2, w2 = net.predict(v, x)
        np.testing.assert_allclose(p, p2)
        np.testing.assert_allclose(w, w2)
        self.assertTrue(((0 <= w) & (w <= 1) & (p >= 0) & (p <= 1)).all())
        for key in a:
            np.testing.assert_allclose(a[key] @ q * 2, b[key], atol=1.0e-10)

    def test_unused_echoes(self):
        net = self.net()
        u = self.r.normal(size=(625, 2, 96)) + 1j * self.r.normal(size=(625, 2, 96))
        first = distill(net, u, self.F)[0]
        u[..., 68:80] = 0
        u[..., 84:] = 0
        for a, b in zip(first, distill(net, u, self.F)[0]):
            for k in a:
                for x, y in zip(a[k], b[k]):
                    np.testing.assert_allclose(x, y)
