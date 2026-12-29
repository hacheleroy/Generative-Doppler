import json, unittest
import numpy as np
from continuous_flow import kernel, draw, predict, conditional, coherence, iq


class Flow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((iq.OUT / "continuous_flow.json").read_text())
        cls.model = cls.data["models"]["80"]["Dynamic"]

    def test_irregular(self):
        time = np.array([-5.0, 0.5, 2.0, 4.0])
        q = np.array([0.0, 7.5, 21.0])
        m, sd, beta, c, prior = conditional(self.model, time, q)
        self.assertGreater(np.linalg.eigvalsh(c).min(), 0)
        self.assertGreater(np.linalg.eigvalsh(prior - c).min(), -1e-8)
        x = np.tile(m[:4], (4, 1))
        v = draw(self.model, x, time, q, 12000, 17)
        np.testing.assert_allclose(v.mean(0), np.tile(m[4:], (3, 1)), atol=1.2)
        np.testing.assert_allclose(v.var(0).ravel(), np.diag(c), rtol=0.06)

    def test_order(self):
        rng = np.random.default_rng(42)
        u = rng.normal(size=(5, 9, 2, 128)) + 1j * rng.normal(size=(5, 9, 2, 128))
        x = coherence(u)
        np.testing.assert_allclose(x, coherence(2j * u))
        for half in [0, 1]:
            for model, n in [
                (self.model, 4),
                (self.data["models"]["80"]["Static"], 32),
            ]:
                np.testing.assert_allclose(
                    predict(model, x, half, n)[0],
                    predict(model, x, half, n, True)[0],
                    atol=1e-9,
                )
        self.assertFalse(
            np.allclose(
                predict(self.model, x, 0, 16)[0], predict(self.model, x, 0, 16, True)[0]
            )
        )

    def test_same_targets(self):
        for r in self.data["results"]:
            self.assertEqual(r["summary"]["count"], 8**6)
            self.assertEqual([u["n"] for u in r["pumps"]], [619, 276, 163])
            if r["model"] == "Dynamic" and r["echoes"] == 4:
                self.assertAlmostEqual(r["vsReversed"]["excess"], 0)
