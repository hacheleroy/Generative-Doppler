"""Paired conditional flow matching and likelihood flow on held-out IQ spectra."""

import json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from spectrum_flow import (
    records,
    target,
    features,
    transform,
    spectrum,
    fit,
    draw,
    scores,
    OUT,
)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(65, 48), nn.SiLU(), nn.Linear(48, 24))
        self.field = nn.Sequential(
            nn.Linear(51, 112),
            nn.SiLU(),
            nn.Linear(112, 112),
            nn.SiLU(),
            nn.Linear(112, 112),
            nn.SiLU(),
            nn.Linear(112, 26),
        )

    def forward(self, y, t, c):
        return self.field(torch.cat([y, t, c], -1))


def train(x, p, seed):
    torch.manual_seed(seed)
    net = Velocity()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    y = torch.Tensor(transform(p))
    x = torch.Tensor(x)
    for _ in range(28):
        for j in torch.randperm(len(x)).split(256):
            z = torch.randn_like(y[j])
            t = torch.rand(len(j), 1)
            u = y[j] - z
            pred = net(z + t * u, t, net.context(x[j]))
            loss = (pred - u).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def integrate(net, z, ctx, steps):
    dt = 1 / steps
    for i in range(steps):
        t = z.new_full((len(z), 1), i * dt)
        mid = z + 0.5 * dt * net(z, t, ctx)
        z = z + dt * net(mid, t + 0.5 * dt, ctx)
    return z


@torch.no_grad()
def generate(net, x, g, count=96, steps=12):
    result = []
    for q in np.array_split(x, 1 + len(x) // 128):
        z = torch.Tensor(g.normal(size=(len(q) * count, 26)))
        c = net.context(torch.Tensor(q)).repeat_interleave(count, 0)
        y = integrate(net, z, c, steps)
        result.append(spectrum(y.numpy().reshape(len(q), count, 26)))
    return np.concatenate(result)


def calibration(samples, truth):
    r = scores(samples, truth)
    u = truth[:, :13].sum(-1)
    mass = samples[:, :, :13].sum(-1)
    delta = []
    for level in (50, 80, 90):
        alpha = 1 - level / 100
        lo, hi = np.quantile(mass, [alpha / 2, 1 - alpha / 2], axis=1)
        cov = float(((u >= lo) & (u <= hi)).mean())
        r[f"coverage{level}"] = cov
        delta.append(abs(cov - level / 100))
        if level == 90:
            r["interval_score"] = float(
                np.mean(
                    hi
                    - lo
                    + 2 / alpha * (np.maximum(0, lo - u) + np.maximum(0, u - hi))
                )
            )
    r["mean_gap"] = float(np.mean(delta))
    return r


def experiment(cache, mice):
    tubes, animal, test = records(cache, mice)
    data = np.vstack([tubes, animal])
    x, p = features(data[:, :4]), target(data)
    rows = {}
    for seed in range(771, 774):
        nf = fit(x, p, seed)
        fm = train(x, p, seed)
        rows[seed] = {}
        for name, y in test.items():
            obs = features(y[:, :4])
            ref = target(y)
            row = {}
            for key, net, fn in [("NF", nf, draw), ("FM", fm, generate)]:
                samples = fn(net, obs, np.random.default_rng(413))
                row[key] = calibration(samples, ref)
            if seed == 771:
                # A numerical control, on a fixed subset of each region.
                refined = generate(fm, obs[:128], np.random.default_rng(413), steps=24)
                row["refinement_mean_abs_power"] = float(
                    abs(refined - samples[:128]).mean()
                )
            rows[seed][name] = row
            print(
                seed,
                name,
                [
                    (k, round(v["energy"], 4), round(v["coverage"], 4))
                    for k, v in row.items()
                    if isinstance(v, dict)
                ],
                flush=True,
            )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "matching.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    names = ["4 mm", "2 mm", "Disk", "Mouse 11", "Mouse 12"]
    fig, ax = plt.subplots(1, 3, figsize=(10.7, 3.8), layout="constrained")
    for axis, key, title in zip(
        ax,
        ["energy", "coverage", "interval_score"],
        ["A   Energy score", "B   Coverage at 90%", "C   Interval score"],
    ):
        for i, (tag, label, c) in enumerate(
            [("NF", "Normalizing flow", "#435b82"), ("FM", "Flow matching", "#0c7d70")]
        ):
            a = np.array([[r[n][tag][key] for n in names] for r in rows.values()])
            v = a.mean(0)
            axis.bar(
                np.arange(5) + 0.37 * (i - 0.5),
                v,
                0.36,
                yerr=[v - a.min(0), a.max(0) - v],
                capsize=2,
                color=c,
                label=label,
            )
        axis.set_xticks(np.arange(5), names, rotation=30, ha="right")
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
    ax[1].axhline(0.9, color=".2", ls=":")
    ax[1].set_ylim(0, 1.05)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    fig.savefig(OUT / "matching.png", dpi=150)


if __name__ == "__main__":
    experiment(Path(sys.argv[1]), Path(sys.argv[2]))
