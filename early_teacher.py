"""Cross-fit early long-IQ pseudo-targets, then estimate from four echoes."""

import sys, json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from regime_transfer import (
    HOLDOUT,
    source,
    combine,
    PUMPS,
    apply,
    descriptors,
    train,
    law,
    iq,
    design,
    adapt,
    student,
    summarize,
    sites,
    summarize_rows,
)
from water_vectors import filtered, maps


def patches(y):
    z, x = np.mgrid[1:24, 1:24]
    dz, dx = np.mgrid[-1:2, -1:2]
    grid = (25 * z + x).ravel()
    return grid, y[grid[:, None] + (25 * dz + dx).ravel()]


def teacher(y, F):
    # Filter this half alone. Select by its own high-pass power.
    if y.shape != (625, 2, 32):
        raise ValueError("32 frames per teacher required")
    h = filtered(y)
    grid, p = patches(h)
    power = np.mean(abs(p[:, 4]) ** 2, axis=(1, 2))
    corr = (p[..., 1:] * p[..., :-1].conj()).sum((1, 3))
    v = np.angle(corr) @ np.linalg.inv(F).T
    return np.argsort(power)[-80:], torch.tensor(v, dtype=torch.double)


def fit_pairs(early, F, encode):
    if early.shape != (625, 2, 64):
        raise ValueError("use only the early 64 frames")
    blocks = []
    for a, b in [(0, 32), (32, 0)]:
        ids, label = teacher(early[..., a : a + 32], F)
        grid, short = patches(early[..., b : b + 32])
        u = np.concatenate([short[ids, ..., k : k + 4] for k in range(0, 32, 4)])
        x = encode(u, F)
        blocks.append((x, label[ids].repeat(8, 1), np.tile(grid[ids] % 25, 8)))
    x, y, pos = map(
        lambda z: torch.cat(z), zip(*[(u, v, torch.tensor(w)) for u, v, w in blocks])
    )
    idx = pos.argsort(stable=True)
    return x[idx], y[idx]


def physical(u, F):
    if u.shape[1:] != (9, 2, 4):
        raise ValueError("four echoes required")
    r = u - u.mean(-1, keepdims=True)
    c = (r[..., 1:] * r[..., :-1].conj()).sum((1, 3))
    energy = (abs(r[..., 1:]) ** 2).sum((1, 3)) * (abs(r[..., :-1]) ** 2).sum((1, 3))
    return torch.tensor(
        np.column_stack(
            [np.angle(c) @ np.linalg.inv(F).T, abs(c) / np.sqrt(energy.clip(1e-30))]
        ),
        dtype=torch.double,
    )


def predict(y, F, encode):
    x, v = fit_pairs(y[..., :64], F, encode)
    z, w = fit_pairs(y[..., :64], F, physical)
    result = []
    for t in (64, 80):
        grid, u = patches(y[..., t : t + 4])
        test = encode(u, F)
        result.append(
            dict(
                Mean=adapt(x * 0, v, test * 0),
                IQ=adapt(z, w, physical(u, F)),
                Hybrid=adapt(x, v, test),
            )
        )
    return result


def run(root):
    torch.set_num_threads(1)
    fit = combine([source(root, 448, p) for p in PUMPS])
    u, v, F = fit
    sd = (apply(F, v) - descriptors(u, F)[1]).square().mean(0).sqrt()
    ref = F.double().norm(dim=2).median(0).values
    nets = [train(fit, seed, True) for seed in [5901, 5902, 5903]]

    @torch.no_grad()
    def encode(u, matrix):
        if u.shape[1:] != (9, 2, 4):
            raise ValueError("four echoes required")
        F = torch.Tensor(matrix).expand(len(u), 2, 2)
        return design(
            law(nets, "Gated", (torch.tensor(u, dtype=torch.cfloat), None, F), sd, ref),
            F,
        )

    # Predict for all interior sites before reading maps or old scores.
    output = {}
    for key in HOLDOUT:
        a = np.load(root / (key + "beams.npz"))
        output[key] = predict(a["y"][:, [0, 3]], a["matrix"][[0, 3]] / 1000, encode)
    previous = json.loads((iq.OUT / "regime_transfer.json").read_text())["rows"]
    rows = []
    for key in HOLDOUT:
        v, _ = maps(root, key)
        for i, pred in enumerate(output[key], 1):
            grid, d, _ = sites(root, key, i)
            sel = (grid // 25 - 1) * 23 + grid % 25 - 1
            target = torch.tensor(v[i, grid] * 1000, dtype=torch.double)
            r = next(
                r for r in previous if r["key"] == key and r["start"] == [32, 64, 80][i]
            )
            assert np.array_equal(grid, r["grid"])
            row = {
                k: r[k] for k in ["key", "start", "Frozen", "Adapted", "speed", "depth"]
            }
            for k, (m, cov) in pred.items():
                row[k] = summarize(*student((m[sel], cov), target), target)
            rows.append(row)
    (iq.OUT / "early_teacher.json").write_text(
        json.dumps(dict(rows=rows), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (k, c) in enumerate(
        zip(
            ["Frozen", "Mean", "IQ", "Hybrid", "Adapted"],
            ["#7c8eaa", "#cc8239", "#478ab1", "#00806e", "#90619c"],
        )
    ):
        label = ["Frozen", "Teacher mean", "IQ only", "Hybrid", "Supervised"][j]
        print(k, np.round(summarize_rows(rows, k), 3))
        print(
            "edge",
            *[
                round(summarize_rows(rows, k, "depth", a, b)[1], 2)
                for a, b in [(0, 1.000001), (1.000001, 1e6)]
            ]
        )
        values = np.array(
            [summarize_rows([r for r in rows if r["key"] == key], k) for key in HOLDOUT]
        )
        print(np.round(values, 3))
        for a, z in zip(ax, [1, 2, 3]):
            a.bar(
                np.arange(4) + 0.17 * (j - 2), values[:, z], 0.16, color=c, label=label
            )
    ax[2].axhline(0.8, color=".3", ls="--")
    for a, title in zip(
        ax, ["Vector RMSE (mm/s)", "Joint NLL (nats)", "80% marginal coverage"]
    ):
        a.set(title=title, xticks=range(4), xticklabels=HOLDOUT)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(iq.OUT / "early_teacher.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
