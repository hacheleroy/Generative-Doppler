import json, unittest
import numpy as np
from local_mixture import draw, features, targets, mean_features, iq


class TestMixture(unittest.TestCase):
    def test_draw(self):
        w = np.array([[0.25, 0.75]])
        m = np.array([[[0.0, 1.0], [4.0, 5.0]]])
        v = np.ones_like(m)
        samples = draw(
            (np.zeros((1, 2)), np.array([0.5, 0.5]), np.log(w), m, v), 50000, 74
        )
        np.testing.assert_allclose(samples.mean((0, 1)), [3, 4], atol=0.04)
        np.testing.assert_allclose(samples.var((0, 1)), [4.5, 4.5], atol=0.09)

    def test_four(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(392, 9, 2, 4)) + 1j * rng.normal(size=(392, 9, 2, 4))
        a = features(x)
        np.testing.assert_allclose(a, features(2j * x))
        np.testing.assert_allclose(
            mean_features(a)[[64]], mean_features(features(x[[64]]), [15])
        )
        with self.assertRaises(ValueError):
            features(x[..., :3])

    def test_local_centering(self):
        y = np.arange(392 * 2).reshape(392, 2)
        valid = np.ones(392, bool)
        valid[98::49] = False
        m, keep = targets(y, valid)
        self.assertFalse(keep[::49].any())
        np.testing.assert_allclose((y - m).reshape(8, 49, 2)[:, 1:].mean(0), 0)

    def test_rotations(self):
        r = json.loads((iq.OUT / "local_mixture.json").read_text())
        self.assertEqual(len(r), 30)
        for t in r:
            a = t["summary"]
            self.assertEqual(a["Total"]["n"], 1058)
            self.assertEqual(a["Local"]["n"], 959)
            self.assertEqual(a["Local"]["count"], 8**6)
            self.assertAlmostEqual(a["FrozenMean"]["bits"], a["Total"]["bits"])
            if t["name"] == "Position":
                self.assertAlmostEqual(a["Total"]["excess"], 0)
            if t["name"] in ["Constant", "IQ", "Position"]:
                self.assertAlmostEqual(a["FrozenMean"]["excess"], 0)
                self.assertAlmostEqual(a["Local"]["excess"], 0)
