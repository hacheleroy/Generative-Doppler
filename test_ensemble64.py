import unittest
import numpy as np
from ensemble64 import TRAIN, TEST, features, design, center, metrics, path


class Window(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(100)
        self.u = g.normal(size=(49, 9, 2, 64)) + 1j * g.normal(size=(49, 9, 2, 64))
        x, l = features(self.u)
        self.r = dict(
            x=x, l=l, y=g.normal(size=(16, 49, 2)), ok=g.random((16, 49)) > 0.35
        )

    def test_isolation(self):
        v = self.u.copy()
        v[..., 4:] = 0
        x, l = features(v)
        for a, b in zip(design(self.r, "Four"), design(dict(x=x, l=l), "Four")):
            np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.allclose(l, self.r["l"]))
        with self.assertRaises(ValueError):
            features(v[..., :63])
        for offsets in [TRAIN, TEST]:
            self.assertTrue(np.all(np.diff(sorted(offsets)) >= 64))

    def test_mean_and_local(self):
        r = self.r
        out = metrics(r["y"] + np.array([3, 4]), np.ones(2), r)
        self.assertAlmostEqual(out["mean"], 5.0)
        self.assertAlmostEqual(out["local"], 0.0)
        x = center(r["y"], r["ok"])
        np.testing.assert_allclose((x * r["ok"][..., None]).sum(1), 0, atol=1.0e-12)

    def test_prediction_has_no_camera_input(self):
        r = self.r
        blind = dict(x=r["x"], l=r["l"])
        for tag in ["Full64", "Four"]:
            mu, f = path([r], [blind], tag)
            np.testing.assert_allclose(f.mean(2), 0, atol=1.0e-12)
            np.testing.assert_allclose(mu, path([r], [r], tag)[0])
            shift = path([r], [blind], "Shift64")
            if tag == "Full64":
                np.testing.assert_allclose(shift[0], np.roll(mu, 8, 2))
                np.testing.assert_allclose(shift[1], np.roll(f, 8, 1))
