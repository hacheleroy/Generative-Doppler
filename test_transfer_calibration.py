import unittest
import torch
from transfer_calibration import limits, transport, calibrate, score


class Transfer(unittest.TestCase):
    def test_gaussian(self):
        m = torch.ones(5, 1, 2, dtype=torch.double)
        c, lo, hi = limits((torch.zeros(5, 1), m, m))
        torch.testing.assert_close((hi - lo) / 2, 1.2815515655 * c)

    def test_phase(self):
        w = torch.zeros(1, 1)
        a = torch.tensor([[2.0, 1.0], [0.0, -1.0]])
        _, m, s = transport((w, torch.ones(1, 1, 2), torch.ones(1, 1, 2)), a)
        torch.testing.assert_close(m, torch.tensor([[[3.0, -1.0]]]))
        torch.testing.assert_close(s.square(), torch.tensor([[[5.0, 1.0]]]))

    def test_calibration(self):
        y = torch.arange(1.0, 11.0).view(5, 2)
        u = torch.ones_like(y)
        bounds = 0 * u, -u, u
        r = calibrate([(bounds, y)])
        self.assertEqual(r, 8.0)
        self.assertAlmostEqual(score(bounds, y, r)["scaled"]["coverage"], 0.8)
