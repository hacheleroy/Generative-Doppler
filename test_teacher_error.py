import unittest
import numpy as np
from teacher_error import condition, Joint, observe, simulator


class Teacher(unittest.TestCase):
    def test_condition(self):
        z = np.array([[4.0, 7.0]])
        m, c = condition(np.zeros((1, 4)), np.eye(4)[None], z)
        np.testing.assert_allclose(m[:, :2], 0.5 * z)
        np.testing.assert_allclose(m[:, :2] + m[:, 2:], z)
        np.testing.assert_allclose(c[:, :2] + c[:, 2:], 0, atol=1e-10)

    def test_observation(self):
        with self.assertRaises(ValueError):
            observe(np.ones((4, 9, 2, 4)), np.eye(2))

    def test_conditional_covariance(self):
        F = np.diag([0.002, 0.01])
        v, z, f = simulator(F, 2, 62)
        m, c = Joint(v, z, f).predict(z[:5], f[:5])
        np.testing.assert_allclose(m[:, :2] + m[:, 2:], z[:5])
        self.assertGreater(np.linalg.eigvalsh(c).min(), -1e-6)
