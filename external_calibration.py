"""Jointly optimize CRPS and within-source calibration. No local tail fitting."""

from pathlib import Path
import json, sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from prefix_adapter import (
    OUT,
    packets,
    fit,
    features,
    target,
    records,
    descriptors,
    logits,
    mass,
    train_adapter,
    predict,
    evaluate,
    crps,
)
from spread_control import variants

CASES = ["17", "18", "19", "Acq0", "Acq1"]


def penalty(draws, y, groups):
    # The affine transform is increasing. Interpolate sorted probability draws.
    q = torch.tensor([0.5, 0.8, 0.9], dtype=y.dtype)
    tail = (1 - q) / 2

    def bounds(u):
        r = u * (draws.shape[1] - 1)
        j = r.floor().long()
        return draws[:, j] + (r - j) * (draws[:, j + 1] - draws[:, j])

    lo, hi = bounds(tail), bounds(1 - tail)
    a = (y[:, None] - lo) / 0.012
    b = (hi - y[:, None]) / 0.012
    soft = a.sigmoid() * b.sigmoid()
    return (soft.reshape(groups, -1, 3).mean(1) - q).square().mean()


def joint(f, z, t, groups=3):
    f = f[:, :6]
    mu, sd = f.mean(0), f.std(0).clip(min=1e-6)
    x = torch.Tensor(np.column_stack([np.ones(len(f)), ((f - mu) / sd).clip(-4, 4)]))
    a = torch.Tensor(np.sort(z, axis=1))
    c = torch.quantile(a, 0.5, dim=1, keepdim=True)
    y = torch.Tensor(t)
    w = torch.zeros(7, 2, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=45, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        shift, stretch = (x @ w).clamp(-1, 1).split(1, 1)
        p = (c + shift + stretch.exp() * (a - c)).sigmoid()
        loss = crps(p, y) + 0.5 * penalty(p, y, groups) + 0.001 * w[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return mu, sd, w.detach().numpy()


def main(cache, folder):
    tubes, animal, _ = records(cache, folder)
    data = np.vstack([tubes, animal])
    runs = {}
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        train = []
        for m in [11, 12, 13]:
            y = packets(np.load(folder / f"iq{m}.npy"))
            s = predict(model, y[:, :4], {})["Frozen"]
            train.append((descriptors(y[:, :4]), logits(s), mass(target(y))))
        args = list(map(np.concatenate, zip(*train)))
        pars = {
            "Half": variants(train_adapter(*args, 6))["Half"],
            "Joint": joint(*args),
        }
        runs[seed] = {}
        for k in CASES:
            if k.isdigit():
                y = packets(np.load(folder / f"iq{k}.npy"))
            else:
                y = np.load(folder / f"{k}.npy").reshape(1875, 32)
            forecasts = predict(model, y[:, :4], pars)
            truth = target(y)
            assert np.allclose(truth.sum(1), 1)
            runs[seed][k] = {name: evaluate(s, truth) for name, s in forecasts.items()}
            print(
                k,
                seed,
                [
                    (n, round(v["crps"], 4), round(v["mean_gap"], 4))
                    for n, v in runs[seed][k].items()
                ],
                flush=True,
            )

    def mean(keys):
        return {
            name: {
                stat: float(
                    np.mean([run[k][name][stat] for k in keys for run in runs.values()])
                )
                for stat in runs[771]["17"][name]
            }
            for name in forecasts
        }

    rows = {k: mean([k]) for k in CASES}
    report = dict(
        mice=mean(CASES[:3]), waterloo=mean(CASES[3:]), cases=rows, seeds=runs
    )
    (OUT / "external.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, key, title in zip(
        axs,
        ["crps", "mean_gap", "coverage90"],
        [
            "A   Positive power CRPS",
            "B   Mean absolute coverage error",
            "C   Coverage at 90%",
        ],
    ):
        for i, (tag, color) in enumerate(
            zip(forecasts, ["#475d80", "#cb722d", "#00796b"])
        ):
            ax.scatter(
                np.arange(5) + 0.18 * (i - 1),
                [rows[k][tag][key] for k in CASES],
                color=color,
                label=tag,
                s=38,
            )
        ax.axvline(2.5, color="0.6", ls=":")
        ax.set_xticks(range(5), ["M17", "M18", "M19", "W0", "W1"])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        if key == "coverage90":
            ax.axhline(0.9, color="0.5", ls="--")
    axs[0].legend(frameon=False, fontsize=9)
    fig.savefig(OUT / "external.png", dpi=175)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
