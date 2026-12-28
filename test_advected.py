import unittest
from advected import *


class Advection(unittest.TestCase):
    def test_wall(self):
        r = np.array([0.001, -0.001])
        for reverse in [True, False]:
            np.testing.assert_array_equal(speed(r, 0.001, reverse), 0)
        x, z = position(0, r, 0, 0.03, TIMES[-1])
        np.testing.assert_allclose((z - Z0) * A - x * B, r + 0.03 * TIMES[-1])

    def test_phase(self):
        v = 0.08
        scatter = (np.zeros(1), np.zeros(1), np.ones(1))
        das = focus(np.zeros(1), np.array([Z0]))
        y = packet(scatter, 0, 0, das)
        np.testing.assert_allclose(y, np.repeat(y[:, :1], 4, axis=1))
        y = packet(scatter, v * B, v * A, das)
        self.assertEqual(y.shape, (1, 4))
        np.testing.assert_allclose(velocity(y, NY), v, atol=0.002)

    def test_shear(self):
        r = np.array([-0.0005, 0, 0.0005])
        np.testing.assert_allclose(speed(r, 0.001, False), [0.3, 0.4, 0.3])
        self.assertLess(speed(r, 0.001, True)[0], 0)
