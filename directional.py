"""Keep four view spectra separate and audit shared versus disjoint target times."""

from pathlib import Path
import sys, json
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import helmert
from scipy.special import softmax
from water_vectors import vector, filtered, feat, maps
from spectrum_flow import OUT


def packet(y, G, start, sites, split):
    a = y[sites, :, start : start + 32]
    v = vector(filtered(a[:, :, 4 : 20 if split else 32]), G)
    tail = a[:, :, 20 if split else 4 :]
    power = np.abs(np.fft.fft(tail, axis=2)[:, :, 1:]) ** 2
    z = np.log(power.clip(min=1e-30)) @ helmert(power.shape[-1]).T
    return feat(a[:, :, :4]), v, z


def signal(v, G, n):
    phase = v @ G.T
    omega = 2 * np.pi * np.arange(1, n) / n
    return np.cos(phase[..., None] - omega) @ helmert(n - 1).T


def fit(train, G):
    x, v, z = train
    n = z.shape[-1] + 2
    u = x.mean(0), x.std(0).clip(min=1e-8)
    X = (x - u[0]) / u[1]
    X = np.column_stack([np.ones(len(X)), X])
    ridge = 50 * np.eye(X.shape[1])
    ridge[0, 0] = 0
    proj = np.linalg.solve(X.T @ X + ridge, X.T)
    w = proj @ v
    dev = v - X @ w
    cov = dev.T @ dev / len(dev) + 1e-8 * np.eye(2)
    baseline = proj @ z.reshape(len(z), -1)
    residual = z - (X @ baseline).reshape(z.shape)
    var = (residual**2).mean(0).clip(min=1e-6)

    # Subtract the analytic mean under the predicted Gaussian velocity.
    def delta(v, mu, g):
        scale = np.exp(-0.5 * np.diag(g @ cov @ g.T))[:, None]
        return signal(v, g, n) - scale * signal(mu, g, n)

    d = delta(v, X @ w, G)
    alpha = np.clip(np.sum(residual * d / var) / np.sum(d * d / var), 0, 1.5)

    # Exploratory heterogeneity check based only on observed temporal variation.
    cuts = np.quantile(x[:, -4:].mean(1), [0.25, 0.5, 0.75])

    def bins(a):
        return np.searchsorted(cuts, a[:, -4:].mean(1))

    gate = []
    for j in range(4):
        ix = bins(x) == j
        gate.append(
            float(
                np.clip(
                    np.sum(residual[ix] * d[ix] / var)
                    / max(1.0e-9, np.sum(d[ix] ** 2 / var)),
                    0,
                    1.5,
                )
            )
        )

    def predict(x):
        xx = np.column_stack([np.ones(len(x)), (x - u[0]) / u[1]])
        return xx @ w, (xx @ baseline).reshape(len(x), 4, n - 2)

    def evaluate(test, mask):
        x, v, z = test
        mu, m = predict(x)

        def gain(g, coef=alpha):
            d = coef * delta(v, mu, g)
            return (((z - m) * d - 0.5 * d * d) / var).sum((1, 2)) / 4

        scores = {
            "aligned": gain(G),
            "adaptive": gain(G, np.array(gate)[bins(x), None, None]),
            "adaptive_flip": gain(
                G * np.array([-1.0, 1.0]), np.array(gate)[bins(x), None, None]
            ),
            "opposite_x": gain(G * np.array([-1.0, 1.0])),
            "axial": gain(G * np.array([0.0, 1.0])),
            "opposite": gain(-G),
        }
        return dict(
            alpha=alpha,
            gate=gate,
            cuts=cuts.tolist(),
            high42={k: r[mask].mean() for k, r in scores.items()},
            **{k: r.mean() for k, r in scores.items()},
            depth_quintiles=scores["aligned"].reshape(5, -1).mean(1).tolist()
        )

    def sample(x, seed, count=64):
        g = np.random.default_rng(seed)
        mu, m = predict(x)
        a = mu[:, None, :] + g.multivariate_normal(
            np.zeros(2), cov, size=(len(x), count)
        )
        b = (
            m[:, None]
            + np.array(gate)[bins(x), None, None, None] * delta(a, mu[:, None], G)
            + g.normal(size=(len(x), count, 4, n - 2)) * np.sqrt(var)
        )
        return a, softmax(b @ helmert(n - 1), axis=-1)

    return evaluate, sample


def main(folder):
    results = {}
    for split in (False, True):
        data = {}
        for k in ["Acq0", "Acq1"]:
            a = np.load(folder / (k + "beams.npz"))
            y, G = a["y"], a["matrix"]
            c = np.arange(len(y)) % 25
            train = tuple(
                map(np.vstack, zip(*[packet(y, G, j, c < 11, split) for j in (0, 32)]))
            )
            test = packet(y, G, 64, c >= 14, split)
            data[k] = (train, test, G)
        rows = {}
        for source, (train, _, G) in data.items():
            evaluate, sample = fit(train, G)
            for k, (_, test, g) in data.items():
                np.testing.assert_allclose(G, g)
                key = ("Local" if source == k else "Transfer") + k[-1]
                p = maps(folder, k)[1][1, np.arange(625) % 25 >= 14]
                rows[key] = evaluate(test, p >= np.quantile(p, 0.85))
                a, b = sample(test[0], 697)
                np.testing.assert_allclose(b.sum(-1), 1)
                rows[key]["sample_velocity_sd"] = a.std(1).mean(0).tolist()
        results["split" if split else "same"] = rows
    (OUT / "directional.json").write_text(
        json.dumps(results, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(results))
    prev = json.loads((OUT / "phase_coupling.json").read_text())["means"]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.85), layout="constrained")
    tags = ["Local0", "Local1", "Transfer0", "Transfer1"]
    for a, block, keys, labels, title in zip(
        ax,
        [prev, results["same"], results["split"]],
        [
            ["shared", "gain"],
            ["adaptive", "high", "flip"],
            ["adaptive", "high", "flip"],
        ],
        [
            ["Shared index", "Projection"],
            ["All 275", "Top 42", "Flip, top 42"],
            ["All 275", "Top 42", "Flip, top 42"],
        ],
        [
            "A   Compounded, 28 echoes",
            "B   Four views, same 28 echoes",
            "C   Four views, 16 then 12",
        ],
    ):
        for i, (key, label) in enumerate(zip(keys, labels)):
            h = 0.78 / len(keys)
            a.bar(
                np.arange(4) + h * (i - (len(keys) - 1) / 2),
                [
                    (
                        block[t]["high42"][
                            "adaptive" if key == "high" else "adaptive_flip"
                        ]
                        if key in ["high", "flip"]
                        else block[t][key]
                    )
                    for t in tags
                ],
                0.95 * h,
                label=label,
                color={
                    "shared": "#536887",
                    "opposite_x": "#d38340",
                    "adaptive": "#536887",
                    "flip": "#d38340",
                }.get(key, "#008475"),
            )
        a.set_title(title, fontsize=11)
        a.set_xticks(range(4), ["W0", "W1", "W0", "W1"])
        a.axhline(0, color=".2", lw=0.7)
        a.axvline(1.5, ls=":", color=".6")
        a.set_xlabel("Local                    Transfer")
        a.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.21),
            ncol=3,
            fontsize=8,
            frameon=False,
            columnspacing=0.8,
            handlelength=1,
        )
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Log score gain (nats per spectrum)")
    fig.savefig(OUT / "directional.png", dpi=165)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
