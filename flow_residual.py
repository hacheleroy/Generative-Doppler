"""Learn packet contrasts on Twente with optical repeatability noise."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.linalg import helmert
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
from registered_flow import (
    acquire,
    features,
    beams,
    steering,
    hilbert,
    positions,
    DT,
    SCALE,
    PUMPS,
    hi,
    displacement,
)


def prepare(folder, p, start):
    high = start > 0
    im, raw, e, fs, c, fc = acquire(folder, p, high, start)
    if start == 256:
        iq, th = beams(hilbert(raw, axis=1), e, fs, c, 0)
        x, _ = features(iq, th, steering(fc, c, DT))
    else:
        f = folder / (f"late{p}.npz" if high else f"reg{p}_0.npz")
        x = np.load(f)["0"]
    im = im.astype(float)
    im -= gaussian_filter(im, (0, 3, 3))
    rows = [
        displacement(a, b)
        for packet in im.reshape(-1, 4, *im.shape[1:])
        for a, b in zip(packet, packet[1:])
    ]
    d, ok, cc = [np.stack(t).reshape((16, 3, 49) + t[0].shape[1:]) for t in zip(*rows)]
    vel = d * (SCALE / DT)
    vel[..., 1] += 0.011 * vel[..., 0]
    np.savez(folder / f"res{p}_{start}.npz", x=x[..., :20], vel=vel, ok=ok, cc=cc)
    print(p, start, ok.any(1).sum(), flush=True)


# All velocities in mm/s. Only the optical observation model sees camera quality.
Z = positions()
D = cdist(Z, Z)
K = np.exp(-0.5 * (D / 5) ** 2)
SM = K / K.sum(1, keepdims=True)
P = (Z - Z.mean(0)) / Z.std(0)
REG = [10.0, 100.0, 1000.0, 10000.0]
METHODS = ["Flat", "Space", "Context", "Local", "Weighted"]


def packets(data):
    ok = data["ok"]
    n = ok.sum(1)
    y = (data["vel"] * ok[..., None]).sum(1) / n.clip(1)[..., None]
    cc = (data["cc"] * ok).sum(1) / n.clip(1)
    ss = ((data["vel"] - y[:, None]) ** 2 * ok[..., None]).sum(1)
    return [
        dict(x=x, y=a, n=b, low=c < 0.45, ss=d)
        for x, a, b, c, d in zip(data["x"], y, n, cc, ss)
    ]


def calibration(train):
    # Pool squared deviations per axis and degree of freedom within each quality bin.
    res = []
    for low in (False, True):
        num = den = 0
        for r in train:
            valid = (r["n"] > 1) & (r["low"] == low)
            num += r["ss"][valid].sum()
            den += 2 * (r["n"][valid] - 1).sum()
        res.append(float(num / max(den, 1)))
    x = np.concatenate([r["x"] for r in train])
    return np.array(res), x.mean(0), x.std(0).clip(0.01)


def design(x, model, method):
    s = (x - model[1]) / model[2]
    base = np.c_[P, P**2, P[:, 0] * P[:, 1], K[:, ::4]]
    if method == "Flat":
        return np.zeros((len(x), 1))
    if method == "Space":
        return base
    context = (P[:, :, None] * s.mean(0)).reshape(len(x), -1)
    if method == "Context":
        return np.c_[base, context]
    return np.c_[base, context, s, SM @ s]


def noise(r, model):
    return (model[0][r["low"].astype(int)] + (0.1 * SCALE / DT) ** 2) / r["n"].clip(1)


def contrast(r, model, method, shift=None, strong=False):
    i = np.flatnonzero(r["n"] >= (2 if strong else 1))
    H = helmert(len(i))
    f = design(r["x"] if shift is None else shift, model, method)[i]
    return H @ f, H @ r["y"][i], H, noise(r, model)[i], K[np.ix_(i, i)]


def fit(train, model, method, reg):
    A = B = 0
    for r in train:
        x, y, h, e, _ = contrast(r, model, method)
        if method == "Weighted":
            # 5 mm/s working residual scale for fitting the mean.
            w = np.linalg.solve((h * (1 + e / 25)) @ h.T, x).T
        else:
            w = x.T
        A += w @ x
        B += w @ y
    return np.linalg.solve(A + reg * np.eye(len(A)), B)


def residuals(data, model, method, coef, shift=False, strong=False):
    for j, r in enumerate(data):
        if (r["n"] >= (2 if strong else 1)).sum() < 2:
            continue
        x, y, H, e, k = contrast(
            r, model, method, data[(j + 8) % len(data)]["x"] if shift else None, strong
        )
        yield y - x @ coef, H, e, k


def mse(rows):
    return sum((a * a).sum() for a, *_ in rows) / sum(h.shape[1] for a, h, *_ in rows)


def evaluate(rows, sigma, rho, optical=True):
    nll = ndim = hits = count = 0
    errors = []
    for r, h, e, k in rows:
        cov = sigma**2 * ((1 - rho) * np.eye(len(e)) + rho * k)
        if optical:
            cov += np.diag(e)
        c = h @ cov @ h.T
        l = np.linalg.cholesky(c)
        nll += (
            np.log(2 * np.pi) * len(r)
            + 2 * np.log(l.diagonal()).sum()
            + 0.5 * (np.linalg.solve(l, r) ** 2).sum()
        )
        ndim += r.size
        sd = np.sqrt(np.diag(h.T @ c @ h))
        a = h.T @ r
        hits += (abs(a) <= 1.281551566 * sd[:, None]).sum()
        count += len(e)
        errors.append(float(np.mean((a * a).sum(1))))
    return dict(
        rmse=float(np.sqrt(mse(rows))),
        nll=float(nll / ndim),
        coverage=float(hits / (2 * count)),
        count=count,
        packet_mse=errors,
    )


def select(train, method):
    folds = []
    for p in train:
        pool = sum([r for k, r in train.items() if k != p], [])
        cal = calibration(pool)
        folds.append((pool, cal, train[p]))
    stats = []
    for reg in REG:
        rows = [
            list(residuals(data, cal, method, fit(pool, cal, method, reg)))
            for pool, cal, data in folds
        ]
        stats.append((np.mean([mse(v) for v in rows]), reg, sum(rows, [])))
    _, reg, rows = min(stats, key=lambda s: s[0])
    # Choose spatial residual covariance on held-pump training errors.
    _, sig, rho = min(
        (evaluate(rows, s, r)["nll"], s, r)
        for s in (6, 10, 15, 20, 25, 30, 40)
        for r in (0.0, 0.5, 0.9)
    )
    return reg, sig, rho


def run(folder):
    data = {
        (p, s): packets(dict(np.load(folder / f"res{p}_{s}.npz")))
        for p in PUMPS
        for s in (0, 128, 256)
    }
    out = {}
    for unseen in (False, True):
        tag = "Excluded" if unseen else "Represented"
        out[tag] = {}
        for p in PUMPS:
            train = {q: data[q, 0] for q in PUMPS if not unseen or q != p}
            pool = sum(train.values(), [])
            model = calibration(pool)
            row = out[tag][p] = dict(variance=model[0].tolist(), results={})
            for method in METHODS:
                reg, s, rho = select(train, method)
                coef = fit(pool, model, method, reg)
                rec = row["results"][method] = dict(reg=reg, sigma=s, rho=rho)
                for start in [128, 256]:
                    test = data[p, start]
                    rows = list(residuals(test, model, method, coef))
                    rec[start] = evaluate(rows, s, rho)
                    if method == "Weighted":
                        rec[start]["no_camera_noise"] = evaluate(rows, s, rho, False)
                        rec[start]["shifted"] = evaluate(
                            list(residuals(test, model, method, coef, True)), s, rho
                        )
                        rec[start]["strong"] = evaluate(
                            list(residuals(test, model, method, coef, strong=True)),
                            s,
                            rho,
                        )
            print(
                tag,
                p,
                [(k, round(v[256]["rmse"], 3)) for k, v in row["results"].items()],
                flush=True,
            )
    (hi.OUT / "flow_residual.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    colors = ["#647480", "#9e6650", "#76487c", "#4566aa", "#007c71"]
    for a, (key, r), title in zip(
        ax[:2], out.items(), ["A   Represented pump", "B   Excluded pump"]
    ):
        for k, c, m in zip(METHODS, colors, "o^v+s"):
            vals = [r[p]["results"][k][256]["rmse"] for p in PUMPS]
            a.plot(PUMPS, vals, marker=m, color=c, label=k)
        a.set(
            xticks=PUMPS, xlabel="Pump voltage (V)", ylabel="Centred vector RMSE (mm/s)"
        )
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    a = ax[2]
    for j, (key, r) in enumerate(out.items()):
        y = [r[p]["results"]["Weighted"][256]["coverage"] * 100 for p in PUMPS]
        a.plot(PUMPS, y, marker="os"[j], color=["#007c71", "#76487c"][j], label=key)
    a.axhline(80, color="#657279", ls="--")
    a.set(
        xticks=PUMPS,
        xlabel="Pump voltage (V)",
        ylabel="Marginal coverage (%)",
        ylim=(0, 102),
    )
    a.set_title(
        "C   Weighted model, 80% intervals", loc="left", weight="bold", fontsize=11
    )
    a.legend(frameon=False, loc="lower left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(hi.OUT / "flow_residual.png", dpi=165)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--prepare" in sys.argv:
        for start in [0, 128, 256]:
            for p in PUMPS:
                prepare(folder, p, start)
    run(folder)
