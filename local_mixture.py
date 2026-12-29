"""Non-Gaussian four-echo fluctuations around an independently fitted mean."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, ndtr
import torch
from torch import nn
import matplotlib.pyplot as plt
from continuous_flow import TRAIN, TEST, twente, iq, PUMPS, shifts
from missing_iq import positions

SCALE = 20.0


def features(u):
    if u.shape[1:] != (9, 2, 4):
        raise ValueError("four echoes required")
    cols = []
    for a in [u, np.diff(u, axis=-1)]:
        for lag in (1, 2):
            l, r = a[..., lag:], a[..., :-lag]
            z = (l * r.conj()).sum((1, 3)) / np.sqrt(
                (abs(l) ** 2).sum((1, 3)) * (abs(r) ** 2).sum((1, 3))
            ).clip(1e-25)
            cols.extend([z.real, z.imag])
    return np.column_stack(cols)


def targets(y, valid):
    y = y.reshape(8, 49, 2)
    v = valid.reshape(8, 49)
    count = v.sum(0)
    mean = (y * v[..., None]).sum(0) / count.clip(1)[:, None]
    return np.tile(mean, (8, 1)), (v & (count >= 3)).ravel()


def window(root, p, k):
    u, _, y, valid = twente(root, p, k, True)
    m, keep = targets(y, valid)
    return features(u[..., :4]), y, valid, m, keep


def mean_features(x, sites=None):
    xy = positions()
    xy = (xy - xy.mean(0)) / xy.std(0)
    if sites is None and len(x) % 49:
        raise ValueError("specify site indices for partial windows")
    q = np.tile(xy, (len(x) // 49, 1)) if sites is None else xy[sites]
    return np.column_stack([np.ones(len(x)), q, q**2, q[:, 0] * q[:, 1], x])


def dist(net, x):
    z = net(x).reshape(len(x), -1, 5)
    return (
        torch.log_softmax(z[:, :, 0], 1),
        z[:, :, 1:3],
        0.08 + nn.functional.softplus(z[:, :, 3:]),
    )


def train(x, y, k, seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, k * 5))
    opt = torch.optim.AdamW(net.parameters(), lr=0.012, weight_decay=0.01)
    x, y = torch.Tensor(x), torch.Tensor(y / SCALE)
    for _ in range(120):
        w, m, s = dist(net, x)
        ll = w - (s.log() + 0.5 * ((y[:, None] - m) / s).square()).sum(-1)
        loss = -torch.logsumexp(ll, 1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


def fit(source, seed):
    x, y, valid, mean, keep = map(np.concatenate, zip(*source))
    mu = x.mean(0)
    sd = x.std(0).clip(1e-5)
    x = ((x - mu) / sd).clip(-4, 4)
    h = mean_features(x)[valid]
    coefs = {}
    for tag in ["Position", "IQ", "Both"]:
        matrix = h.copy()
        if tag == "Position":
            matrix[:, 6:] = 0
        if tag == "IQ":
            matrix[:, 1:6] = 0
        ridge = np.eye(h.shape[1]) * 0.1
        ridge[0, 0] = 0
        beta = np.linalg.solve(
            matrix.T @ matrix / len(h) + ridge, matrix.T @ mean[valid] / len(h)
        )
        tau = np.mean((matrix @ beta - mean[valid]) ** 2, 0)
        coefs[tag] = (beta, tau)
    residual = (y - mean)[keep]
    models = {}
    for name, k in [("Constant", 3), ("Gaussian", 1), ("Mixture", 3)]:
        a = x[keep] if name != "Constant" else np.zeros_like(x[keep])
        models[name] = train(a, residual, k, seed)
    return mu, sd, coefs, models


@torch.no_grad()
def predict(model, x, name, sites=None):
    mu, sd, coefs, nets = model
    beta, tau = coefs.get(name, coefs["Both"])
    if name in ("Position", "IQ"):
        name = "Constant"
    x = ((x - mu) / sd).clip(-4, 4)
    base = mean_features(x, sites) @ beta
    if name == "Constant":
        x = np.zeros_like(x)
    w, m, s = dist(nets[name], torch.Tensor(x))
    return (
        base,
        tau,
        w.numpy().astype(float),
        m.numpy() * SCALE,
        (s.numpy() * SCALE) ** 2,
    )


def draw(pred, count, seed):
    base, tau, w, m, v = pred
    rng = np.random.default_rng(seed)
    a = np.exp(w)
    a /= a.sum(1, keepdims=True)
    label = (
        (rng.random((len(a), count, 1)) > np.cumsum(a, 1)[:, None])
        .sum(-1)
        .clip(max=a.shape[1] - 1)
    )
    i = np.arange(len(a))[:, None]
    return (
        base[:, None]
        + m[i, label]
        + rng.normal(size=(len(a), count, 2)) * np.sqrt(v[i, label] + tau)
    )


def logp(y, w, m, v):
    return logsumexp(
        w - 0.5 * (np.log(2 * np.pi * v) + (y - m) ** 2 / v).sum(-1), axis=-1
    )


def evaluate(pred, y, valid, mean, keep, sigma):
    base, tau, w, m, v = pred
    residual = (np.exp(w)[:, :, None] * m).sum(1)
    total = base + residual
    rows = {}
    for mode in ["Total", "FrozenMean", "Local"]:
        ix = np.flatnonzero(keep if mode == "Local" else valid)
        donor = (ix[:, None] + 49 * np.arange(8)) % len(y)
        truth = y[ix]
        var = v[donor] + sigma**2
        a = m[donor]
        if mode == "Local":
            truth = truth - mean[ix]
            err = truth - residual[ix]
            ref = truth
        else:
            var = var + tau
            a = a + (
                base[donor, None, :] if mode == "Total" else base[ix, None, None, :]
            )
            err = truth - total[ix]
            ref = truth - base[ix]
        ll = logp(truth[:, None, None, :], w[donor], a, var) / np.log(2)
        good = valid[donor]
        pit = (
            np.exp(w[ix, :, None])
            * ndtr((truth[:, None] - a[:, 0]) / np.sqrt(var[:, 0]))
        ).sum(1)
        rows[mode] = dict(
            covered=int(((pit >= 0.05) & (pit <= 0.95)).sum()),
            n=len(ix),
            shift_sum=ll.sum(0).tolist(),
            sse=float((err**2).sum()),
            ref=float((ref**2).sum()),
            valid_diff=float((ll[:, 0] - (ll * good).sum(1) / good.sum(1)).sum()),
            contrast=float(
                (
                    ll[:, 0]
                    - np.logaddexp.reduce(ll * np.log(2), axis=1) / np.log(2)
                    + 3
                ).sum()
            ),
        )
    return rows


def aggregate(rows):
    a = shifts([dict(r, kl=0) for r in rows])
    del a["kl"]
    a["bits"] = -a.pop("gain")
    a["rmse"] = np.sqrt(sum(r["sse"] for r in rows) / a["n"])
    a["base_rmse"] = np.sqrt(sum(r["ref"] for r in rows) / a["n"])
    a["coverage90"] = sum(r["covered"] for r in rows) / (2 * a["n"])
    return a


def run(root):
    torch.set_num_threads(1)
    data = {(p, k): window(root, p, k) for p in PUMPS for k in TRAIN + TEST}
    records = []
    for seed in [740, 741, 742]:
        bank = {
            p: fit([data[q, k] for q in PUMPS if q != p for k in TRAIN], seed)
            for p in PUMPS
        }
        for name in ["Position", "IQ", "Constant", "Gaussian", "Mixture"]:
            for sigma in [0.0, 15.0]:
                folds = []
                for p in PUMPS:
                    for k in TEST:
                        x, *labels = data[p, k]
                        r = evaluate(predict(bank[p], x, name), *labels, sigma)
                        folds.append(dict(pump=p, start=k, **r))
                agg = {key: aggregate([r[key] for r in folds]) for key in r}
                per = {
                    p: aggregate([r["Local"] for r in folds if r["pump"] == p])
                    for p in PUMPS
                }
                records.append(
                    dict(
                        seed=seed,
                        name=name,
                        sigma=sigma,
                        folds=folds,
                        summary=agg,
                        pumps=per,
                    )
                )
                print(
                    seed,
                    name,
                    sigma,
                    [
                        [round(t[k], 5) for k in ["rmse", "bits", "excess", "rank"]]
                        for t in agg.values()
                    ],
                    flush=True,
                )
    (iq.OUT / "local_mixture.json").write_text(json.dumps(records, allow_nan=False))
    plot(records)


def plot(records):
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.9), layout="constrained")
    for j, (name, c) in enumerate(
        zip(["Constant", "Gaussian", "Mixture"], ["#657a99", "#b97a4e", "#007964"])
    ):
        sel = [r["summary"] for r in records if r["name"] == name and r["sigma"] == 0]
        for b, key, title in zip(
            ax[1:],
            ["rmse", "bits", "excess"],
            [
                "Vector RMSE (mm/s)",
                "Log loss (bits / vector)",
                "Excess over shifts (bits)",
            ],
        ):
            labels = (
                ["Total", "Local"]
                if key != "excess"
                else ["Total", "FrozenMean", "Local"]
            )
            values = np.array([[r[k][key] for k in labels] for r in sel])
            x = np.arange(len(labels)) + 0.23 * (j - 1)
            b.scatter(x, values.mean(0), color=c, label=name, zorder=3, s=36)
            b.vlines(x, values.min(0), values.max(0), colors=c, lw=2)
            b.set(
                xticks=range(len(labels)),
                xticklabels=[s.replace("FrozenMean", "Fixed mean") for s in labels],
                title=title,
            )
            b.spines[["top", "right"]].set_visible(False)
    for j, k in enumerate(["Position", "IQ", "Constant"]):
        v = np.mean(
            [
                r["summary"]["Total"]["base_rmse"]
                for r in records
                if r["name"] == k and r["sigma"] == 0
            ]
        )
        ax[0].bar(j, v, color="#607390", width=0.63)
        ax[0].text(j, v + 0.4, f"{v:.2f}", ha="center", fontsize=9)
    ax[0].set(
        xticks=range(3),
        xticklabels=["Position", "IQ", "Both"],
        title="Mean only (mm/s)",
    )
    ax[0].margins(y=0.16)
    ax[0].spines[["top", "right"]].set_visible(False)
    ax[3].axhline(0, color="0.5", lw=0.8)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(iq.OUT / "local_mixture.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
