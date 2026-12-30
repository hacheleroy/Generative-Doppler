import unittest, json
import numpy as np
import torch
from future_echo import choose, gate, Forecaster, INDEX, segments, sample, iq


class TestFuture(unittest.TestCase):
    def test_no_peeking(self):
        torch.manual_seed(77)
        u = torch.randn(49, 9, 2, 64, dtype=torch.cfloat)
        model = Forecaster()
        policy = gate()
        v = segments(u)
        a = choose(policy, v[..., 14:16])
        x = v.clone()
        mask = torch.ones(len(v), 20, dtype=torch.bool)
        mask.scatter_(1, INDEX[a], False)
        x = x + mask[:, None] * 100
        torch.testing.assert_close(a, choose(policy, x[..., 14:16]))
        for y, z in zip(model(v, a), model(x, a)):
            torch.testing.assert_close(y, z)
        u[..., 16:20] += 100
        torch.testing.assert_close(segments(u)[..., :16], v[..., :16])
        with self.assertRaises(ValueError):
            choose(policy, v)
        self.assertEqual(len(torch.unique(INDEX, dim=0)), 15)
        self.assertTrue(torch.all(torch.diff(INDEX) > 0))

    def test_joint_draw(self):
        torch.manual_seed(77)
        a = torch.zeros(1, 1, 4, dtype=torch.cfloat)
        l = torch.eye(4)[None]
        l[0, 3, 0] = 0.5
        x = sample(a, l, 30000)[0, :, 0]
        torch.testing.assert_close(
            (x.T @ x.conj() / len(x)).real, l[0] @ l[0].T, atol=0.025, rtol=0.01
        )

    def test_saved(self):
        rows = json.loads((iq.OUT / "future_echo.json").read_text())["rows"]
        self.assertEqual(len(rows), 18)
        for r in rows:
            self.assertEqual(sum(r["counts"]), 147)
            self.assertAlmostEqual(r["scores"]["Adaptive"][0], r["shifts"][0])
            self.assertAlmostEqual(
                r["scores"]["Shifted"][0], np.mean(r["shifts"][1:]), places=5
            )
