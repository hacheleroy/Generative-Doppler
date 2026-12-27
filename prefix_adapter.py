"""Learn a spatial recalibration of a frozen conditional spectrum using four-echo inputs."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.ndimage import uniform_filter
import torch
import matplotlib.pyplot as plt
from transfer_calibration import (
    records,
    features,
    fit,
    target,
    draw,
    mass,
    logits,
    calibration,
    OUT,
)
from repeat_transfer import packets

METHODS = ["Frozen", "Prefix", "Spatial"]


def descriptors(x):
    if x.shape != (1875, 4):
        raise ValueError(
            "Expected 25 by 25 locations, three packets, four input echoes"
        )
    u = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-20)
    r = (u[:, :-1].conj() * u[:, 1:]).sum(1)
    v = u[:, 0].conj() * u[:, 3]
    f = np.column_stack(
        [r.real, r.imag, abs(r), v.real, v.imag, abs(u.sum(1)) ** 2 / 4]
    )
    # Each context uses only contemporary prefixes, without mixing packet times.
    grids = f.reshape(25, 25, 3, -1)
    context = uniform_filter(grids, size=(5, 5, 1, 1), mode="reflect")
    return np.column_stack([f, context.reshape(f.shape)])


def crps(x, y):
    # Empirical scalar CRPS, using sorted draws and all pairs.
    n = x.shape[1]
    weight = (2 * torch.arange(n, dtype=x.dtype) + 1 - n) / n
    return (abs(x - y[:, None]) - x * weight).mean()


def train_adapter(f, z, t, dim):
    mu, sd = f[:, :dim].mean(0), f[:, :dim].std(0).clip(min=1e-6)
    x = torch.tensor(
        np.column_stack([np.ones(len(f)), ((f[:, :dim] - mu) / sd).clip(-4, 4)]),
        dtype=torch.float32,
    )
    a = torch.tensor(np.sort(z, axis=1), dtype=x.dtype)
    center = torch.quantile(a, 0.5, dim=1, keepdim=True)
    truth = torch.tensor(t, dtype=x.dtype)
    w = torch.zeros(dim + 1, 2, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=32, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        shift, stretch = (x @ w).clamp(-1, 1).split(1, 1)
        p = torch.sigmoid(center + shift + stretch.exp() * (a - center))
        loss = crps(p, truth) + 0.001 * w[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return mu, sd, w.detach().numpy()


def apply(f, s, params):
    mu, sd, w = params
    x = np.column_stack([np.ones(len(f)), ((f[:, : len(mu)] - mu) / sd).clip(-4, 4)])
    shift, stretch = np.split((x @ w).clip(-1, 1), 2, axis=1)
    z = logits(s)
    c = np.median(z, axis=1, keepdims=True)
    m = expit(c + shift + np.exp(stretch) * (z - c))
    a, b = s[..., :13], s[..., 13:]
    return np.concatenate(
        [
            a / a.sum(-1, keepdims=True) * m[..., None],
            b / b.sum(-1, keepdims=True) * (1 - m[..., None]),
        ],
        -1,
    )


def predict(model, prefix, adapters):
    f = descriptors(prefix)
    s = draw(model, features(prefix), np.random.default_rng(413))
    return {"Frozen": s, **{name: apply(f, s, v) for name, v in adapters.items()}}


def evaluate(s, p):
    scores = calibration(s, p)
    scores["crps"] = float(
        crps(torch.tensor(np.sort(mass(s), 1)), torch.tensor(mass(p)))
    )
    return scores


def main(cache, mice):
    tubes, animal, _ = records(cache, mice)
    data = np.vstack([tubes, animal])
    runs = {}
    load = lambda m: packets(np.load(mice / f"iq{m}.npy"))
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        train = []
        for m in [11, 12, 13]:
            y = load(m)
            s = predict(model, y[:, :4], {})["Frozen"]
            train.append((descriptors(y[:, :4]), logits(s), mass(target(y))))
        args = list(map(np.concatenate, zip(*train)))
        adapters = {
            k: train_adapter(*args, d) for k, d in [("Prefix", 6), ("Spatial", 12)]
        }
        scores = {}
        for m in (14, 15, 16):
            for acq, key in enumerate([str(m), f"{m}_repeat"], 1):
                y = load(key)
                forecasts = predict(model, y[:, :4], adapters)
                p = target(y)
                row = {k: evaluate(s, p) for k, s in forecasts.items()}
                scores[f"{m}-{acq}"] = row
                print(
                    seed,
                    key,
                    [round(r["coverage"], 3) for r in row.values()],
                    flush=True,
                )
        runs[seed] = scores

    def aggregate(keys):
        return {
            k: {
                met: float(
                    np.mean([run[i][k][met] for run in runs.values() for i in keys])
                )
                for met in row[k]
            }
            for k in METHODS
        }

    report = dict(
        training=[11, 12, 13],
        means=aggregate(scores),
        by_acquisition={i: aggregate([i]) for i in scores},
        seeds=runs,
    )
    print(report["means"])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "prefix_adapter.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    plot(report["by_acquisition"])


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    for a, key, title in zip(
        ax,
        ["crps", "coverage", "interval_score"],
        ["A   Positive power CRPS", "B   Coverage at 90%", "C   Interval score"],
    ):
        for j, (name, c) in enumerate(zip(METHODS, ["#3f5477", "#c27131", "#00796b"])):
            a.scatter(
                np.arange(6) + 0.19 * (j - 1),
                [v[name][key] for v in rows.values()],
                label=name,
                color=c,
                s=35,
                marker=["o", "s", "D"][j],
            )
        a.set(
            xticks=np.arange(6),
            xticklabels=list(rows),
            xlabel="Mouse and recording",
            title=title,
        )
        a.spines[["top", "right"]].set_visible(False)
    ax[1].axhline(0.9, ls="--", color=".3")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(OUT / "prefix_adapter.png", dpi=145)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
