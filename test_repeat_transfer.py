import unittest
import numpy as np
from unittest.mock import patch
from repeat_transfer import packets, earlier_scale, forecasts


class Repeat(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(81)
        self.y = g.normal(size=(60, 32)) + 1j * g.normal(size=(60, 32))
        self.draws = g.dirichlet(np.ones(27), size=(60, 96))

    def test_grid(self):
        data = np.arange(96).reshape(1, 1, 96)
        z = packets(np.broadcast_to(data, (200, 200, 96)))
        self.assertEqual(z.shape, (1875, 32))
        np.testing.assert_array_equal(z[2], np.arange(64, 96))

    def test_only_first_quarter(self):
        with patch("repeat_transfer.draw", return_value=self.draws[:15]):
            k = earlier_scale(None, self.y)
            self.y[15:] = 0
            self.assertEqual(k, earlier_scale(None, self.y))

    def test_repeat_prefix_only(self):
        with patch("repeat_transfer.draw", return_value=self.draws):
            with self.assertRaises(ValueError):
                forecasts(None, self.y, 1.0, 1.0)
            pred = forecasts(None, self.y[:, :4], 1.0, 1.0)
            np.testing.assert_allclose(pred["Frozen"], pred["Same mouse"])
