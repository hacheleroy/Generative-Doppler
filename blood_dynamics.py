"""Generate velocity paths from one packet and score future Twente observations."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from ensemble64 import load, fit, path, TRAIN, TEST, PUMPS, hi, DT
from distilled_iq import short
from echo_information import iq

LAGS = [0, 1, 4, 8]
TAGS = ["Independent", "Static", "Shuffled", "Learned"]
D = np.abs(np.subtract.outer(np.arange(16), np.arange(16)))


def features(u):
    # One spatial field, four echoes. This is the entire observation interface.
    return dict(x=short(u)[None], l=None)


def encode(train, rows, penalties):
    a, b = path(train, rows, "Four")
    i, j = penalties
    return a[i, j, :, None] + b[i]


def kernel(params, lag):
    offset, scale, rho, noise = params
    return offset + scale * rho**lag


def objective(x, y, mask):
    # Masked exact Gaussian marginal over observed optical measurements.
    offset, scale, noise = np.exp(x[:3])
    rho = x[3]
    R = rho**D
    K = offset + scale * R + noise * np.eye(16)
    pair = mask[:, :, None] & mask[:, None, :]
    cov = pair * K + np.eye(16) * (~mask[:, None, :])
    P = np.linalg.inv(cov)
    u = (P @ y[..., None])[..., 0]
    value = 0.5 * (np.linalg.slogdet(cov)[1] + (u * y).sum(1)).sum()
    G = 0.5 * ((P - u[:, :, None] * u[:, None, :]) * pair).sum(0)
    grad = np.array(
        [
            offset * G.sum(),
            scale * (G * R).sum(),
            noise * np.trace(G),
            scale * (G * D * R).sum() / rho,
        ]
    )
    return value, grad


def estimate(y, mask):
    y = np.where(mask, y, 0.0)
    var = np.var(y[mask])
    z = minimize(
        objective,
        [np.log(var / 3)] * 3 + [0.7],
        args=(y, mask),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-6.0, 12.0)] * 3 + [(0.001, 0.999)],
        options=dict(ftol=1.0e-10),
    )
    if not z.success:
        raise RuntimeError(z.message)
    o, s, e = np.exp(z.x[:3])
    return [float(o), float(s), float(z.x[3]), float(e)]


def train_model(train):
    # Never use the same interval to train and calibrate its four-echo summary.
    rows = []
    for s in TRAIN:
        tr = [r for r in train if r["start"] != s]
        hold = [r for r in train if r["start"] == s]
        z = encode(tr, hold, fit(tr, "Four")[:2])
        rows.extend([dict(r, z=q) for r, q in zip(hold, np.split(z, len(hold)))])
    ok = np.stack([r["ok"] for r in rows])
    Y = np.stack([r["y"] for r in rows])
    Z = np.stack([r["z"] for r in rows])

    # Site means with five pseudo-observations at the pooled mean.
    def mean(a):
        return ((a * ok[..., None]).sum((0, 1)) + 5 * a[ok].mean(0)) / (
            5 + ok.sum((0, 1))
        )[:, None]

    m = mean(Y)
    center = mean(Z)
    a = Y - m
    b = Z - center
    mask = ok.transpose(0, 2, 1).reshape(-1, 16)
    rng = np.random.default_rng(815)
    perm = rng.random((len(rows), 16)).argsort(1)
    reindex = np.repeat(perm, 49, axis=0)
    params = []
    shuffled = []
    for axis in (0, 1):
        y = a[..., axis].transpose(0, 2, 1).reshape(-1, 16)
        params.append(estimate(y, mask))
        shuffled.append(
            estimate(
                np.take_along_axis(y, reindex, 1), np.take_along_axis(mask, reindex, 1)
            )
        )
    # Fit the scalar joint Gaussian moments for latent velocity and its IQ proxy.
    var = (b[ok] ** 2).mean(0).clip(0.01)
    cross = (a[ok] * b[ok]).mean(0)
    latent = np.array([kernel(p, 0) for p in params])
    corr = np.clip(cross / np.sqrt(latent * var), -0.99, 0.99)
    return dict(
        params=params,
        shuffled=shuffled,
        mean=m.tolist(),
        center=center.tolist(),
        var=var.tolist(),
        corr=corr.tolist(),
        penalties=list(fit(train, "Four")[:2]),
    )


def conditional(model, z, lags, tag):
    # The controls change temporal dependence only, keeping h=0 identical.
    if tag not in TAGS:
        raise ValueError(tag)
    h = np.asarray(lags)
    if z.shape != (49, 2) or h[0] != 0 or np.any(np.diff(h) <= 0):
        raise ValueError("input or lags")
    m = np.asarray(model["mean"])
    b = (z - model["center"]) / np.sqrt(model["var"])
    means = []
    cov = []
    noise = []
    for i, p in enumerate(model["params"]):
        a = kernel(p, 0)
        d = np.abs(np.subtract.outer(h, h))
        base = model["shuffled"][i] if tag == "Shuffled" else p
        r = kernel(base, d) / kernel(base, 0)
        if tag == "Independent":
            r = np.eye(len(d))
        if tag == "Static":
            r = np.ones_like(d)
        t = model["corr"][i] * r[:, 0]
        means.append(m[None, :, i] + np.sqrt(a) * t[:, None] * b[None, :, i])
        cov.append(a * (r - np.outer(t, t)))
        noise.append(p[3])
    return np.stack(means, -1), np.stack(cov), np.array(noise)


def sample(model, z, rng, draws=128):
    # Marginal paths per location, independent innovations across sites and axes.
    mu, cov, _ = conditional(model, z, LAGS, "Learned")
    w = np.linalg.cholesky(cov)
    return mu + np.einsum("ahj,djsa->dhsa", w, rng.normal(size=(draws, *mu.shape)))


def energy(values, row):
    # Joint proper score on the observed portion of each future velocity path.
    # Two independent draws per replicate, common standard normals across controls.
    idx = np.arange(16 - max(LAGS))[:, None] + np.array(LAGS)
    valid = row["ok"][idx].transpose(0, 2, 1)
    keep = valid.sum(-1) >= 2
    mask = valid[keep]
    Y = row["y"][idx].transpose(0, 2, 1, 3)[keep]
    pred = np.stack([m for m, _, _ in values[: len(idx)]]).transpose(0, 2, 1, 3)[keep]
    cov, noise = values[0][1:]
    L = np.linalg.cholesky(cov + noise[:, None, None] * np.eye(len(LAGS)))

    def norm(x):
        return np.sqrt((np.square(x).sum(-1) * mask).sum(-1) / mask.sum(-1))

    rng = np.random.default_rng(8159)

    def draw():
        return np.einsum("ahj,dsja->dsha", L, rng.normal(size=(128, *Y.shape)))

    a, b = draw(), draw()
    return dict(
        n=int(keep.sum()), score=float((norm(a + pred - Y) - 0.5 * norm(a - b)).mean())
    )


def score(model, Z, row, tag):
    values = [conditional(model, z, LAGS, tag) for z in Z]
    out = dict(joint=energy(values, row))
    for j, h in enumerate(LAGS):
        pred = np.stack([p[j] for p, _, _ in values[: 16 - h]])
        cov, noise = values[0][1:]
        var = cov[:, j, j] + noise
        ok = row["ok"][h:]
        err = (pred - row["y"][h:])[ok]
        out[h] = dict(
            n=len(err),
            rmse=float(np.sqrt((err**2).sum(1).mean())),
            nll=float(0.5 * np.mean(np.log(2 * np.pi * var) + err**2 / var)),
            coverage=np.mean(abs(err) < 1.281551566 * np.sqrt(var), axis=0).tolist(),
        )
    return out


def run(root):
    data = {(p, s): load(root, p, s) for p in PUMPS for s in TRAIN + TEST}
    out = {}
    for left in [None] + PUMPS:
        tr = [data[p, s] for p in PUMPS if p != left for s in TRAIN]
        model = train_model(tr)
        print(left, model["params"], model["shuffled"], model["corr"], flush=True)
        dest = out["all" if left is None else left] = dict(model=model, windows=[])
        for p in PUMPS if left is None else [left]:
            for s in TEST:
                u = iq(root, p, s)
                # Batch only independent four-echo calls. No test camera inputs.
                Z = encode(
                    tr,
                    [features(u[..., j : j + 4]) for j in range(0, 64, 4)],
                    model["penalties"],
                )
                draws = sample(model, Z[0], np.random.default_rng(11))
                dest["windows"].append(
                    dict(
                        pump=p,
                        start=s,
                        draws=draws[:5, :, 24].tolist(),
                        results={k: score(model, Z, data[p, s], k) for k in TAGS},
                    )
                )
    (hi.OUT / "blood_dynamics.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    lags = np.array(LAGS) * 4000 * DT
    m = out["all"]["model"]
    for i, c in enumerate(["#a25930", "#31598a"]):
        for key, style in [("params", "-"), ("shuffled", "--")]:
            p = m[key][i]
            h = np.arange(16)
            ax[0].plot(
                h * 4000 * DT,
                kernel(p, h) / kernel(p, 0),
                ls=style,
                color=c,
                label=["x", "z"][i] + (" shuffled" if style == "--" else ""),
            )
    ax[0].legend(frameon=False, fontsize=8, ncol=2)
    ax[0].set_ylabel("Latent correlation")
    for tag, c, mark in zip(TAGS, ["#637488", "#b16633", "#96658f", "#00786a"], "osx^"):
        for a, k in zip(ax[1:], ["rmse", "nll"]):
            a.plot(
                lags,
                [
                    np.mean(
                        [
                            w["results"][tag][h][k]
                            for p in PUMPS
                            for w in out[p]["windows"]
                        ]
                    )
                    for h in LAGS
                ],
                marker=mark,
                color=c,
                label=tag,
            )
    ax[1].set_ylabel("Vector RMSE (mm/s)")
    ax[2].set_ylabel("NLL (nats/component)")
    for a, title in zip(
        ax, ["A   Fitted dynamics", "B   Excluded pump", "C   Predictive density"]
    ):
        a.set_xlabel("Forecast horizon (ms)")
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(hi.OUT / "blood_dynamics.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
