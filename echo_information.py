"""Twente context ablation and a finite-state information experiment."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.special import xlogy
import matplotlib.pyplot as plt
from ensemble64 import TRAIN, TEST, SM, PUMPS, DT, hi, load, fit, path, metrics

WIDTH = [4, 8, 16, 32, 64]
BINS = 32
PHASE = 2 * np.pi * np.arange(BINS) / BINS
CARRIER = 3.3783785e6
SPEED = 1509.6
PERIOD = 1000 * SPEED / (DT * CARRIER * (1 + np.cos(np.deg2rad(10))))


def iq(root, p, s):
    if s in [0, 64, 384, 512, 640]:
        return np.load(root / f"long{p}_{s}.npy")
    return np.load(root / f"ensemble{p}_{s}.npz")["u"]


def context(u, n):
    if n not in WIDTH or u.shape != (49, 9, 2, 64):
        raise ValueError("context shape")
    # Non-overlapping windows, identical lag list and feature dimension at all widths.
    z = u.reshape(49, 9, 2, -1, n).transpose(3, 0, 1, 2, 4)
    cols = []
    for a, lags in [(z, [1, 2, 3]), (z - z.mean(-1, keepdims=True), [1, 2])]:
        for lag in lags:
            x, y = a[..., lag:], a[..., :-lag]
            r = (x * y.conj()).sum((2, 4)) / np.sqrt(
                (abs(x) ** 2).sum((2, 4)) * (abs(y) ** 2).sum((2, 4))
            ).clip(1.0e-14)
            cols.extend([r.real, r.imag, abs(r)])
    f = np.concatenate(cols, axis=2)
    return np.repeat(np.concatenate([f, SM @ f], axis=2), n // 4, axis=0)


def coherence(u):
    x, y = u[..., 1:], u[..., :-1]
    return abs((x * y.conj()).sum((1, 3))) / np.sqrt(
        (abs(x) ** 2).sum((1, 3)) * (abs(y) ** 2).sum((1, 3))
    ).clip(1.0e-14)


def smooth(loglike, keep):
    # Uniform stationary prior with probability keep of retaining the state,
    # otherwise redraw from the uniform grid. Independent IQ starts per packet.
    l = np.exp(loglike - loglike.max(axis=-1, keepdims=True))

    def norm(a):
        return a / a.sum(-1, keepdims=True)

    def advance(a):
        return keep * norm(a) + (1 - keep) / l.shape[-1]

    a = np.ones_like(l)
    for t in range(1, len(a)):
        a[t] = advance(a[t - 1] * l[t - 1])
    b = 1.0
    for t in reversed(range(len(a))):
        a[t] *= b
        b = advance(b * l[t])
    return norm(a * l)


def entropy(p):
    return -xlogy(p, p).sum(-1) / np.log(2.0)


def simulate(rho, keep, seed, draws=4096):
    rng = np.random.default_rng(seed)
    state = rng.integers(BINS, size=(16, draws))
    for j in range(1, 16):
        state[j] = np.where(rng.random(draws) < keep, state[j - 1], state[j])

    def normal():
        return (
            rng.normal(size=state.shape) + 1j * rng.normal(size=state.shape)
        ) / np.sqrt(2)

    x = normal()
    cross = 0.0
    for _ in range(3):
        y = rho * np.exp(1j * PHASE[state]) * x + np.sqrt(1 - rho * rho) * normal()
        cross += y * x.conj()
        x = y
    ll = 2 * rho / (1 - rho * rho) * (cross[..., None] * np.exp(-1j * PHASE)).real
    result = {}
    for n in WIDTH:
        h = n // 4
        z = ll.reshape(-1, h, draws, BINS).transpose(1, 0, 2, 3)
        info = np.log2(BINS) - entropy(smooth(z, keep)).mean((0, 1))
        result[n] = dict(
            bits=float(info.mean()), se=float(info.std(ddof=1) / np.sqrt(draws))
        )
    return result


def measured(root, raw):
    obs = {(p, s): load(root, p, s) for p, s in raw}
    result = {}
    for n in WIDTH:
        rows = {k: dict(r, l=context(raw[k], n)) for k, r in obs.items()}
        group = result[n] = {}
        for left in [None] + PUMPS:
            train = [rows[p, s] for p in PUMPS if p != left for s in TRAIN]
            test = [rows[p, s] for p in PUMPS if left in (None, p) for s in TEST]
            dest = group.setdefault("represented" if left is None else "excluded", {})
            i, j, var = fit(train, "Full64")
            mu, f = path(train, test, "Full64")
            for r, pred in zip(test, np.split(mu[i, j, :, None] + f[i], len(test))):
                dest.setdefault(r["pump"], {})[r["start"]] = dict(
                    **metrics(pred, var, r), penalties=[i, j], var=var.tolist()
                )
        # Positive transfer control. Same-voltage recordings, disjoint time blocks.
        for start in TEST:
            train = [rows[p, s] for p in PUMPS for s in TEST if s != start]
            test = [rows[p, start] for p in PUMPS]
            dest = group.setdefault("within", {})
            i, j, var = fit(train, "Full64")
            mu, f = path(train, test, "Full64")
            for r, pred in zip(test, np.split(mu[i, j, :, None] + f[i], len(test))):
                dest.setdefault(r["pump"], {})[r["start"]] = dict(
                    **metrics(pred, var, r), penalties=[i, j], var=var.tolist()
                )
        print(n, flush=True)
    return result


def summary(records, setting, n, key):
    return np.mean([w[key] for r in records[n][setting].values() for w in r.values()])


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for keep, tag, c in zip(
        [0.0, 0.8, 1.0],
        ["Redraw", "Keep 80%", "Constant"],
        ["#687887", "#b26832", "#00796a"],
    ):
        ax[0].plot(
            WIDTH,
            [out["channel"][120][keep][n]["bits"] for n in WIDTH],
            color=c,
            marker="o",
            label=tag,
        )
    ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_ylabel("Bits per radial state")
    r = out["observed"]
    for setting, c in [
        ("represented", "#00796a"),
        ("excluded", "#92517d"),
        ("within", "#34609b"),
    ]:
        for a, k in zip(ax[1:], ["rmse", "nll"]):
            v = np.array([summary(r, setting, n, k) for n in WIDTH])
            if k == "nll":
                v = (v[0] - v) / np.log(2)
            a.plot(WIDTH, v, marker="o", color=c, label=setting.capitalize())
    ax[1].set_ylabel("Vector RMSE (mm/s)")
    ax[1].legend(frameon=False, fontsize=8)
    ax[2].set_ylabel("Log score gain (bits/component)")
    ax[2].axhline(0, color="#687887", ls=":")
    for a, title in zip(
        ax,
        [
            "A   Model, 120 V coherence",
            "B   Twente velocity",
            "C   Twente vs four echoes",
        ],
    ):
        a.set(xscale="log", xticks=WIDTH, xticklabels=WIDTH, xlabel="Echoes available")
        a.minorticks_off()
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(hi.OUT / "echo_information.png", dpi=165)


def run(root):
    raw = {(p, s): iq(root, p, s) for p in PUMPS for s in TRAIN + TEST}
    rho = {p: float(np.median([coherence(raw[p, s]) for s in TRAIN])) for p in PUMPS}
    out = dict(period_mm_s=PERIOD, rho=rho, observed=measured(root, raw), channel={})
    for p in PUMPS:
        out["channel"][p] = {k: simulate(rho[p], k, 1746 + p) for k in (0.0, 0.8, 1.0)}
    (hi.OUT / "echo_information.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
