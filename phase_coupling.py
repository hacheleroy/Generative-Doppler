"""Physically directed spectral shifts in the four-echo Waterloo experiment."""

from pathlib import Path
import json, sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from spectrum_flow import H, OUT, spectrum
from joint_waterloo import design, fit, predict, draw, log_scores, crps, average
from water_vectors import vector, filtered

OMEGA = np.exp(-2j * np.pi * np.arange(1, 28) / 28)
GRID = np.linspace(0, 1.5, 31)


def harmonic(v, G):
    return np.exp(1j * (v @ G.T)).mean(-1)


def expected(params, G):
    w, m, s = params
    phase = m[..., :2] @ G.T
    var = np.exp(2 * s[..., :2]) @ (G.T**2)
    weight = np.exp(w - logsumexp(w, axis=1, keepdims=True))
    return (weight * np.exp(1j * phase - 0.5 * var).mean(-1)).sum(-1)


def shift(v, G, center):
    # In log-power coordinates this is a centered circular cosine kernel.
    moment = harmonic(v, G) - center
    return (moment[..., None] * OMEGA).real @ H.T


def gains(params, y, G, values, velocity=None):
    w, m, s = params
    z = y[:, None, 2:] - m[:, :, 2:]
    d = shift(y[:, :2] if velocity is None else velocity, G, expected(params, G))[
        :, None, :
    ]
    inv = np.exp(-2 * s[:, :, 2:])
    base = w - (0.5 * z * z * inv + s[:, :, 2:]).sum(-1)
    a = (z * d * inv).sum(-1)
    b = (d * d * inv).sum(-1)
    t = np.asarray(values)[:, None, None]
    return logsumexp(base + t * a - 0.5 * t * t * b, axis=2) - logsumexp(base, axis=1)


def select(train, G, seed):
    x, y = train
    curves = []
    for i in (0, 1):
        a = slice(275 * i, 275 * (i + 1))
        b = slice(275 * (1 - i), 275 * (2 - i))
        model = fit((x[a], y[a]), seed)
        params = predict(model, x[b])
        curves.append(gains(params, y[b], G, GRID).mean(1))
    return GRID[np.mean(curves, 0).argmax()]


def sample(params, G, alpha, seed, count=256):
    # Independent marginal indices before applying the physical shift.
    v = draw(params, seed, count)[:, :, :2]
    z = draw(params, seed + 1013, count)[:, :, 2:]
    z += alpha * shift(v, G, expected(params, G)[:, None])
    return v, spectrum(z)


def evaluate(params, y, G, alpha, seed, earlier):
    truth = spectrum(y[:, 2:])[:, :13].sum(1)

    def forecast(a):
        _, p = sample(params, G, a, seed)
        mass = p[:, :, :13].sum(-1)
        lo, hi = np.quantile(mass, [0.05, 0.95], axis=1)
        return dict(
            crps=crps(mass, truth), coverage=np.mean((lo <= truth) & (truth <= hi))
        )

    def gain(g, v=None):
        return gains(params, y, g, [alpha], v)[0].mean()

    joint, ind = log_scores(params, y)
    return dict(
        alpha=alpha,
        independent=forecast(0),
        physics=forecast(alpha),
        shared=(joint - ind).mean(),
        gain=gain(G),
        reverse=gain(-G),
        axial=gain(G * np.array([0.0, 1.0])),
        earlier=gain(G, earlier),
        sign_flip_x=gain(G * np.array([-1.0, 1.0])),
        fixed_gain=gains(params, y, G, [1])[0].mean(),
    )


def main(folder):
    data = {}
    for k in ["Acq0", "Acq1"]:
        a = np.load(folder / (k + "beams.npz"))
        b, G = a["y"], a["matrix"]
        right = np.arange(len(b)) % 25 >= 14
        earlier = vector(filtered(b[right, :, 36:64]), G)
        train, test = design(b, np.load(folder / (k + ".npy")), G)
        data[k] = (G, train, test, earlier)
    rows = {}
    for source, (G, train, _, _) in data.items():
        for seed in range(801, 806):
            alpha = select(train, G, seed)
            model = fit(train, seed)
            for k, (g, _, (x, y), earlier) in data.items():
                tag = ("Local" if k == source else "Transfer") + k[-1]
                params = predict(model, x)
                r = evaluate(params, y, g, alpha, seed, earlier)
                rows.setdefault(tag, []).append(r)
                print(tag, seed, alpha, r["gain"], flush=True)
    means = {tag: average(vals) for tag, vals in rows.items()}
    print(json.dumps(means, indent=1))
    (OUT / "phase_coupling.json").write_text(
        json.dumps(dict(means=means, runs=rows), indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4), layout="constrained")
    tags = ["Local0", "Local1", "Transfer0", "Transfer1"]
    for a, keys, labels, title in zip(
        ax,
        [
            ["shared", "gain"],
            ["gain", "reverse", "axial", "earlier"],
            ["independent", "physics"],
        ],
        [
            ["Shared index", "Projection"],
            ["Projection", "Reversed", "Axial only", "Earlier proxy"],
            ["Product", "Projection"],
        ],
        [
            "A   Joint gain vs product (nats)",
            "B   Direction controls (nats)",
            "C   Positive power CRPS",
        ],
    ):
        for i, (key, label) in enumerate(zip(keys, labels)):
            values = [means[t][key] for t in tags]
            if a == ax[2]:
                values = [v["crps"] for v in values]
            col = {
                "gain": "#007e73",
                "physics": "#007e73",
                "reverse": "#cc7733",
                "axial": "#445979",
                "earlier": "#a05c8d",
            }.get(key, "#445979")
            width = 0.79 / len(keys)
            a.bar(
                np.arange(4) + (i - (len(keys) - 1) / 2) * width,
                values,
                0.95 * width,
                label=label,
                color=col,
            )
        a.axhline(0, color=".4", lw=0.7)
        a.set_xticks(range(4), ["W0", "W1", "W0", "W1"])
        a.axvline(1.5, color=".6", ls=":")
        a.set_xlabel("Local                     Transfer")
        a.set_title(title, fontsize=11)
        a.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.21),
            frameon=False,
            ncol=2,
            fontsize=8,
        )
        a.spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "phase_coupling.png", dpi=170)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
