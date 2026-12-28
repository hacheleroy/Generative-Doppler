"""Hierarchical mean and contrast prediction on Twente 64-echo ensembles."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from distilled_iq import (
    short,
    acquire,
    beams,
    hilbert,
    PUMPS,
    packets,
    hi,
    SM,
)
from flow_residual import displacement, SCALE, DT

TRAIN = [0, 64, 128, 192, 256]
TEST = [384, 512, 640, 448]


def prepare(root, p, s):
    high = s in TEST
    im, raw, e, fs, c, _ = acquire(root, p, high, s)
    u, _ = beams(hilbert(raw, axis=1), e, fs, c, 0)
    im = im.astype(float)
    im -= gaussian_filter(im, (0, 3, 3))
    pairs = [
        displacement(a, b)
        for packet in im.reshape(-1, 4, *im.shape[1:])
        for a, b in zip(packet, packet[1:])
    ]
    d, ok, cc = [np.stack(t).reshape((16, 3, 49) + t[0].shape[1:]) for t in zip(*pairs)]
    vel = d * (SCALE / DT)
    vel[..., 1] += 0.011 * vel[..., 0]
    np.savez(root / f"ensemble{p}_{s}.npz", u=u, vel=vel, ok=ok, cc=cc)
    print(p, s, ok.any(1).sum(), flush=True)


TAGS = ["Position", "Four", "Mean64", "Full64", "Shift64"]
ALPHAS = np.array([0.003, 0.03, 0.3, 3.0, 30.0])


def features(u):
    if u.shape != (49, 9, 2, 64):
        raise ValueError("64 pulses required")
    x = np.stack([short(u[..., 4 * j : 4 * j + 4]) for j in range(16)])
    # Complex lag, magnitude and coherence after suppressing stationary echoes.
    cols = []
    for z in [u, u - u.mean(-1, keepdims=True)]:
        for lag in (1, 2, 4, 8, 16):
            a, b = z[..., lag:], z[..., :-lag]
            r = (a * b.conj()).sum((1, 3)) / np.sqrt(
                (abs(a) ** 2).sum((1, 3)) * (abs(b) ** 2).sum((1, 3))
            ).clip(1e-14)
            cols.extend([r.real, r.imag, abs(r)])
    q = np.concatenate(cols, 1)
    ctx = np.c_[q, SM @ q]
    return x, np.broadcast_to(ctx, (16, *ctx.shape))


def load(root, p, s):
    if s in [0, 64, 384, 512, 640]:
        u = np.load(root / f"long{p}_{s}.npy")
        d = dict(np.load(root / f"res{p}_{s}.npz"))
    else:
        d = dict(np.load(root / f"ensemble{p}_{s}.npz"))
        u = d["u"]
    x, l = features(u)
    d["x"] = x
    rows = packets(d)
    return dict(
        x=x,
        l=l,
        y=np.stack([r["y"] for r in rows]),
        ok=np.stack([r["n"] > 0 for r in rows]),
        pump=p,
        start=s,
    )


def design(row, tag):
    x, l = row["x"], row["l"]
    if tag == "Shift64":
        x = np.roll(x, 8, 0)
    # No camera support, pump or voltage input at inference.
    if tag == "Position":
        return np.zeros((16, 1)), x[:, :, :5]
    a = x[:, :, 5:23].mean(1)
    b = x[:, :, :41]
    if tag != "Four":
        a = np.c_[a, l[:, :, :30].mean(1)]
        if tag != "Mean64":
            b = np.concatenate([b, l], -1)
    return a, b


def center(x, ok):
    den = ok.sum(1, keepdims=True).clip(1)[..., None]
    return x - (x * ok[..., None]).sum(1, keepdims=True) / den


def data(rows, tag):
    a, b = map(np.concatenate, zip(*(design(r, tag) for r in rows)))
    y = np.concatenate([r["y"] for r in rows])
    ok = np.concatenate([r["ok"] for r in rows])
    return a, b, y, ok


def ridge(X, Y, Q):
    # All penalty candidates share a single spectral decomposition.
    avg = X.mean(0)
    sd = X.std(0).clip(0.01)
    x = (X - avg) / sd
    v, U = np.linalg.eigh(x.T @ x / len(x))
    coeff = U.T @ x.T @ (Y - Y.mean(0)) / len(x)
    w = U @ (coeff[None] / (v[None, :, None] + ALPHAS[:, None, None]))
    return np.einsum("...k,akd->a...d", (Q - avg) / sd, w, optimize=True) + Y.mean(0)


def path(train, test, tag):
    a, b, y, ok = data(train, "Full64" if tag == "Shift64" else tag)
    c, d = map(np.concatenate, zip(*(design(r, tag) for r in test)))
    # Fit spatial contrasts first. Correct training offsets for asymmetric visibility.
    yy = center(y, ok)
    field = ridge(center(b, ok)[ok], yy[ok], np.concatenate([b, d]))
    field -= field.mean(2, keepdims=True)
    offsets = ((y[None] - field[:, : len(a)]) * ok[None, :, :, None]).sum(2) / ok.sum(
        1
    ).clip(1)[None, :, None]
    valid = ok.any(1)
    mu = ridge(
        a[valid], offsets[:, valid].transpose(1, 0, 2).reshape(valid.sum(), -1), c
    )
    mu = mu.reshape(len(ALPHAS), len(c), len(ALPHAS), 2).transpose(2, 0, 1, 3)
    return mu, field[:, len(a) :]


def fit(train, tag):
    # Hold out the same 64-pulse interval across training pumps.
    local = np.zeros(len(ALPHAS))
    total = np.zeros((len(ALPHAS),) * 2 + (2,))
    count = 0
    for s in sorted({r["start"] for r in train}):
        val = [r for r in train if r["start"] == s]
        mu, f = path([r for r in train if r["start"] != s], val, tag)
        _, _, y, ok = data(val, tag)
        local += np.array([(center(y - z, ok)[ok] ** 2).sum() for z in f])
        e = mu[:, :, :, None, :] + f[:, None] - y
        total += (e[:, :, ok] ** 2).sum(2)
        count += ok.sum()
    i = local.argmin()
    j = total[i].sum(-1).argmin()
    return int(i), int(j), total[i, j] / count


def distill(train, test):
    # Both targets and teacher variances come from folds excluding the target window.
    soft = []
    for s in TRAIN:
        tr = [r for r in train if r["start"] != s]
        val = [r for r in train if r["start"] == s]
        i, j, var = fit(tr, "Full64")
        mu, f = path(tr, val, "Full64")
        for r, q in zip(val, np.split(mu[i, j, :, None] + f[i], len(val))):
            # For a constant student variance, the mean target minimises the
            # equal mixture of optical NLL and forward KL from the teacher.
            soft.append(dict(r, y=(r["y"] + q) / 2, teacher=q, teacher_var=var))
    # Freeze the direct student's penalties. Predictive second moment by cross-fit.
    i, j, _ = fit(train, "Four")
    total = np.zeros(2)
    count = 0
    for s in TRAIN:
        sub = [r for r in soft if r["start"] != s]
        val = [r for r in soft if r["start"] == s]
        mu, f = path(sub, val, "Four")
        for r, z in zip(val, np.split(mu[i, j, :, None] + f[i], len(val))):
            y = 2 * r["y"] - r["teacher"]
            err = ((z - y) ** 2 + (z - r["teacher"]) ** 2 + r["teacher_var"]) / 2
            total += err[r["ok"]].sum(0)
            count += r["ok"].sum()
    return i, j, total / count, *path(soft, test, "Four")


def metrics(pred, var, r):
    ok = r["ok"]
    e = pred - r["y"]
    err = e[ok]
    squared = lambda z: float(np.mean(np.sum(z * z, -1)))
    mse = squared(err)
    local = squared(center(e, ok)[ok])
    return dict(
        count=int(ok.sum()),
        rmse=np.sqrt(mse),
        local=np.sqrt(local),
        mean=np.sqrt(max(0, mse - local)),
        nll=float(0.5 * np.mean(np.log(2 * np.pi * var) + err**2 / var)),
        coverage=np.mean(abs(err) <= 1.281551566 * np.sqrt(var), axis=0).tolist(),
    )


def run(root):
    rows = {(p, s): load(root, p, s) for p in PUMPS for s in TRAIN + TEST}
    result = {}
    for left in [None] + PUMPS:
        train = [rows[p, s] for p in PUMPS if p != left for s in TRAIN]
        test = [rows[p, s] for p in PUMPS if left in (None, p) for s in TEST]
        now = result.setdefault("represented" if left is None else "excluded", {})
        for tag in TAGS + ["Student"]:
            if tag == "Student":
                i, j, var, mu, f = distill(train, test)
            else:
                i, j, var = fit(train, "Full64" if tag == "Shift64" else tag)
                mu, f = path(train, test, tag)
            for r, pred in zip(test, np.split(mu[i, j, :, None] + f[i], len(test))):
                now.setdefault(r["pump"], {}).setdefault(r["start"], {})[tag] = dict(
                    **metrics(pred, var, r),
                    variance=var.tolist(),
                    penalty=[ALPHAS[i], ALPHAS[j]],
                )
            print(left, tag, flush=True)
    (hi.OUT / "ensemble64.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(result):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for a, key, title in zip(
        ax,
        ["mean", "local", "nll"],
        ["A   Packet mean", "B   Local fluctuations", "C   Predictive density"],
    ):
        for tag, color, mark in zip(
            TAGS + ["Student"],
            ["#637488", "#ab5f36", "#926390", "#007966", "#32639a", "#c94461"],
            "os^+xD",
        ):
            a.plot(
                PUMPS,
                [
                    np.mean([r[tag][key] for r in v.values()])
                    for v in result["excluded"].values()
                ],
                marker=mark,
                color=color,
                label=tag,
            )
        a.set(
            xticks=PUMPS,
            xlabel="Excluded pump voltage (V)",
            ylabel="NLL (nats/component)" if key == "nll" else "Vector RMSE (mm/s)",
        )
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=6,
        frameon=False,
    )
    fig.savefig(hi.OUT / "ensemble64.png", dpi=165)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--prepare" in sys.argv:
        for p in PUMPS:
            for s in [448, 128, 192, 256]:
                prepare(root, p, s)
    run(root)
