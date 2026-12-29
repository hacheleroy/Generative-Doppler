"""Continuous-time joint Gaussian trajectory model for IQ coherence and optical velocity."""

import sys, json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from echo_budget import indices, BUDGETS, paired, iq, TEST, PUMPS, twente, shifts
from missing_iq import TRAIN

DT = 4.0  # ms


def coherence(u):
    # All consecutive pairs including those straddling a block boundary.
    a, b = u[..., 1:], u[..., :-1]
    z = (a * b.conj()).sum(1) / np.sqrt(
        (abs(a) ** 2).sum(1) * (abs(b) ** 2).sum(1)
    ).clip(1.0e-25)
    return np.concatenate([z.real, z.imag], 1).transpose(0, 2, 1)


def training(root, p):
    rows = []
    for q in PUMPS:
        if q == p:
            continue
        for start in TRAIN:
            a = np.load(root / f"ensemble{q}_{start}.npz")
            ok = a["ok"]
            count = ok.sum(1)
            y = (a["vel"] * ok[..., None]).sum(1) / count.clip(1)[..., None]
            x = coherence(a["u"])
            # Velocity time = midpoint of the four echoes, indexed on the pair grid.
            h = np.full((len(x), 63, 6), np.nan)
            h[:, :, :4] = x
            h[:, 1::4, 4:] = np.where(count[..., None] >= 2, y, np.nan).transpose(
                1, 0, 2
            )
            rows.append(h)
    return np.concatenate(rows)


def moments(data):
    mu = np.nanmean(data, (0, 1))
    scale = np.nanstd(data, (0, 1)).clip(1.0e-7)
    a = (data - mu) / scale
    ok = np.isfinite(a).astype(float)
    a = np.nan_to_num(a)
    target = []
    weight = []
    for k in range(49):

        def product(x):
            return x[:, k:].reshape(-1, 6).T @ x[:, : 63 - k].reshape(-1, 6)

        n = product(ok)
        b = product(a)
        target.append((b + b.T) / (n + n.T).clip(1))
        weight.append(n + n.T)
    w = np.stack(weight)
    # Equal weight per output pair, extra weight at short lags.
    w = np.sqrt(w / w.max(0).clip(1)) / (1 + np.arange(len(w))[:, None, None] / 8)
    return mu, scale, np.stack(target), w / w.sum(0).clip(1e-10)


def fit(m, static=False):
    mu, scale, target, w = m
    torch.manual_seed(73)
    f = torch.eye(6, dtype=torch.double)[None].repeat(4, 1, 1) * 0.5
    f.requires_grad_()
    delta = torch.tensor([1.0, 2.8], dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([f, delta], lr=0.025)
    d = torch.arange(len(w), dtype=torch.double)[:, None, None]
    mask = torch.ones_like(f)
    # Independent measurement noise blocks. Static model allows cross-output
    # dependence only through the time-constant component.
    mask[3, :4, 4:] = mask[3, 4:, :4] = 0
    if static:
        mask[1:3, 4:] = 0
    for _ in range(500):
        tau = 0.2 + delta.exp()
        a = f * mask
        b = a @ a.transpose(1, 2)
        pred = (
            b[0]
            + b[1] * torch.exp(-d / tau[0])
            + b[2] * torch.exp(-d / tau[1])
            + b[3] * (d == 0)
        )
        loss = ((pred - torch.from_numpy(target)).square() * torch.from_numpy(w)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        a = f * mask
        b = (a @ a.transpose(1, 2)).numpy()
        b[3] += np.eye(6) * 0.01
        return dict(
            mu=mu.tolist(),
            scale=scale.tolist(),
            cov=b.tolist(),
            tau_ms=((0.2 + delta.exp()) * DT).tolist(),
        )


def kernel(model, lag):
    d = np.abs(np.asarray(lag))[..., None, None]
    b = np.array(model["cov"])
    a, c = model["tau_ms"]
    return b[0] + b[1] * np.exp(-d / a) + b[2] * np.exp(-d / c) + b[3] * (d == 0)


def conditional(model, time, query=(0.0,)):
    """Joint posterior for any distinct query times in milliseconds."""
    query = np.asarray(query)
    time = np.asarray(time)
    m = np.array(model["mu"])
    sd = np.array(model["scale"])
    prior = (
        kernel(model, np.subtract.outer(query, query))[:, :, 4:, 4:]
        .transpose(0, 2, 1, 3)
        .reshape(len(query) * 2, -1)
    )
    k = (
        kernel(model, np.subtract.outer(time, time))[:, :, :4, :4]
        .transpose(0, 2, 1, 3)
        .reshape(len(time) * 4, -1)
    )
    cross = (
        kernel(model, np.subtract.outer(time, query))[:, :, :4, 4:]
        .transpose(0, 2, 1, 3)
        .reshape(len(time) * 4, -1)
    )
    beta = np.linalg.solve(k, cross)
    units = np.tile(sd[4:], len(query))
    restore = lambda x: x * np.outer(units, units)
    return m, sd, beta, restore(prior - cross.T @ beta), restore(prior)


def draw(model, observed, time, query, count, seed):
    m, sd, beta, c, _ = conditional(model, time, query)
    loc = (((observed - m[:4]) / sd[:4]).ravel() @ beta).reshape(-1, 2) * sd[4:] + m[4:]
    return (
        np.random.default_rng(seed)
        .multivariate_normal(loc.ravel(), c, count)
        .reshape(count, -1, 2)
    )


def predict(model, x, half, length, reverse=False):
    idx = indices(half, length)
    left = idx.min(1) * 4
    a = x[:, left[:, None] + np.arange(length - 1)]
    if reverse:
        a = a[:, :, ::-1]
    relative = (np.arange(length - 1) + left[0] - idx[0, 0] * 4 - 1) * DT
    m, sd, beta, c, prior = conditional(model, relative)
    z = ((a - m[:4]) / sd[:4]).reshape(len(x), 8, -1)
    return m[4:] + sd[4:] * (z @ beta), c, m[4:], prior


def logp(err, c):
    return -0.5 * (np.linalg.slogdet(c)[1] + np.sum((err @ np.linalg.inv(c)) * err, -1))


def score(pred, c, base, prior, y, valid, sigma):
    # Use the same eight synchronized window rotations as iq_gain.scores.
    j, i = np.where(valid.reshape(8, 49))
    target = y.reshape(8, 49, 2)[j, i]
    noise = np.eye(2) * sigma**2
    err = target[:, None] - pred[i]
    post = logp(err, c + noise)
    gain = (post - logp(target - base, prior + noise)[:, None]) / np.log(2)
    s = np.take_along_axis(gain, (j[:, None] + np.arange(8)) % 8, axis=1)
    good = valid.reshape(8, 49).T[i]
    sse = (err[np.arange(len(i)), j] ** 2).sum()
    delta = s[:, 0] - (gain * good).sum(1) / good.sum(1)
    contrast = s[:, 0] - np.logaddexp.reduce(s * np.log(2), axis=1) / np.log(2) + 3
    return dict(
        n=len(i),
        shift_sum=s.sum(0).tolist(),
        sse=float(sse),
        prior_sse=float(((target - base) ** 2).sum()),
        valid_diff=float(delta.sum()),
        contrast=float(contrast.sum()),
    )


def summary(rows):
    a = shifts([dict(r, kl=0) for r in rows])
    del a["kl"]
    for k in ["sse", "prior_sse"]:
        a[k.replace("sse", "rmse")] = np.sqrt(sum(r[k] for r in rows) / a["n"])
    return a


def run(root):
    torch.set_num_threads(1)
    models = {}
    results = []
    for p in PUMPS:
        m = moments(training(root, p))
        models[p] = {k: fit(m, k == "Static") for k in ["Static", "Dynamic"]}
        print(p, models[p]["Dynamic"]["tau_ms"], flush=True)
    inputs = {
        p: coherence(
            np.concatenate(
                [np.load(root / f"ensemble{p}_{k}.npz")["u"] for k in TEST], axis=-1
            )
        )
        for p in PUMPS
    }
    labels = {(p, k): twente(root, p, k, True)[2:] for p in PUMPS for k in TEST}
    for name in ["Static", "Dynamic", "Reversed"]:
        for sigma in [0.0, 7.5, 15.0, 30.0]:
            for n in BUDGETS:
                folds = []
                for p in PUMPS:
                    for h, k in enumerate(TEST):
                        v = predict(
                            models[p]["Dynamic" if name == "Reversed" else name],
                            inputs[p],
                            h,
                            n,
                            name == "Reversed",
                        )
                        rows = score(*v, *labels[p, k], sigma)
                        folds.append(dict(pump=p, start=k, **rows))
                if n == 4:
                    base = folds
                agg = summary(folds)
                per = [summary([r for r in folds if r["pump"] == p]) for p in PUMPS]
                results.append(
                    dict(
                        model=name,
                        sigma=sigma,
                        echoes=n,
                        folds=folds,
                        summary=agg,
                        pumps=per,
                        vs4=paired(
                            [dict(r, kl=0) for r in folds],
                            [dict(r, kl=0) for r in base],
                        ),
                    )
                )
                if sigma == 15:
                    print(
                        name,
                        n,
                        *[
                            round(agg[k], 6)
                            for k in ["gain", "excess", "rank", "rmse", "prior_rmse"]
                        ],
                        flush=True,
                    )
    for r in results:
        if r["model"] == "Dynamic":
            for alt in ["Static", "Reversed"]:
                baseline = next(
                    q
                    for q in results
                    if q["model"] == alt
                    and q["echoes"] == r["echoes"]
                    and q["sigma"] == r["sigma"]
                )
                r["vs" + alt] = paired(
                    [dict(v, kl=0) for v in r["folds"]],
                    [dict(v, kl=0) for v in baseline["folds"]],
                )
    (iq.OUT / "continuous_flow.json").write_text(
        json.dumps(dict(models=models, results=results), allow_nan=False)
    )
    plot(results)


def plot(results):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for name, c in zip(
        ["Static", "Dynamic", "Reversed"], ["#526888", "#007964", "#ab763e"]
    ):
        sel = [r["summary"] for r in results if r["model"] == name and r["sigma"] == 15]
        for a, k, title in zip(
            ax,
            ["gain", "excess", "rmse"],
            [
                "Gain over prior (bits)",
                "Excess over shifts (bits)",
                "Vector RMSE (mm/s)",
            ],
        ):
            a.plot(range(5), [r[k] for r in sel], "o-", color=c, label=name)
            a.set(title=title, xticks=range(5), xticklabels=BUDGETS, xlabel="Echoes")
            a.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(sel[0]["prior_rmse"], color="#b67540", ls="--", label="Prior")
    for a in ax[:2]:
        a.axhline(0, color="#273043", lw=0.6)
    fig.legend(
        *ax[2].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(iq.OUT / "continuous_flow.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
