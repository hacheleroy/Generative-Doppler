"""When should four-echo separation borrow information from neighbors?"""

import json, sys
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import torch
from torch import nn
import matplotlib.pyplot as plt

from spatial_flow import (
    OUT,
    SEEDS,
    TUBES,
    read,
    learn,
    features,
    distribution,
    patches,
    add,
)
from water_vectors import vector


def references(folder, key):
    from external_iq import RangeReader, h5py
    from water_beams import grid

    r = RangeReader(folder / key, key)
    r.url = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/waterloo-carotid/data/{key}.hdf5"
    pts = np.column_stack(grid())
    with h5py.File(r) as f:
        d = f["tracks/track_0/data"]
        co = d["vector_velocity_x/coordinates"][55:265, 65:316]
        values = []
        for k in ("vector_velocity_x", "vector_velocity_z", "power_doppler"):
            a = d[k + "/values"][:96:4, 55:265, 65:316]
            p = RegularGridInterpolator(
                (co[:, 0, 2], co[0, :, 0]), a.transpose(1, 2, 0)
            )(pts)
            values.append(p.reshape(25, 25, 24)[1:-1, 1:-1].reshape(-1, 24).T)
    return np.stack(values, -1)


def experts(nets, x):
    center = features(x, False)
    patch = features(x, True)
    p, q = [
        np.mean([distribution(pair[i], x, i)[0] for pair in nets], 0) for i in [0, 1]
    ]
    # Avoid absolute power and IQ phase in gate features.
    f = torch.cat([center[0], patch[0][:, 9:]], 1)
    return f, p, q, center[2]


def fit_gate(train, nets):
    torch.manual_seed(614)
    g = np.random.default_rng(614)
    gate = nn.Sequential(
        nn.Linear(73, 32),
        nn.SiLU(),
        nn.Linear(32, 16),
        nn.SiLU(),
        nn.Linear(16, 1),
        nn.Sigmoid(),
    )
    opt = torch.optim.AdamW(gate.parameters(), lr=0.003)
    for it in range(650):
        t = train[g.integers(len(train), size=192)]
        b = add(t, g, coherent=bool(it % 2))
        f, p, q, s = experts(nets, t + b)
        target = torch.tensor((b[:, 4] - p) / s, dtype=torch.cfloat)
        diff = torch.tensor((q - p) / s, dtype=torch.cfloat)
        loss = abs(gate(f) * diff - target).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return gate


@torch.no_grad()
def separate(nets, gate, x):
    f, p, q, _ = experts(nets, x)
    w = gate(f).numpy()
    return (
        dict(Pixel=p, Patch=q, Half=(p + q) * 0.5, Adaptive=p + w * (q - p)),
        w.ravel(),
    )


def phantom(nets, gate, test):
    rng = np.random.default_rng(740)
    rows = []
    for tube in TUBES:
        t = test[tube, 0]
        for db in [-30, -20, -10, 0]:
            b = add(t, rng, db, True)
            independent = add(t, rng, db, False)
            independent[:, 4] = b[:, 4]
            edge = b.copy()
            edge[:, [2, 5, 8]] = b[:, [2, 5, 8]].conj()
            for regime, u in zip(
                ["Shared", "Boundary", "Independent"], [b, edge, independent]
            ):
                estimates, w = separate(nets, gate, t + u)
                y = b[:, 4]
                nmse = {
                    k: float(np.sum(abs(v - y) ** 2) / np.sum(abs(y) ** 2))
                    for k, v in estimates.items()
                }
                rows.append(
                    dict(
                        tube=tube,
                        db=db,
                        regime=regime,
                        weight=float(w.mean()),
                        nmse=nmse,
                    )
                )
    return rows


def water(nets, gate, folder):
    rows = []
    for key in ["Acq0", "Acq1"]:
        a = np.load(folder / (key + "beams.npz"))
        grid = a["y"].reshape(25, 25, 4, 96)
        x = patches(grid, np.ones((25, 25), bool))
        G = a["matrix"]
        ref = references(folder, key)
        assert np.isfinite(ref).all()
        for j, r in enumerate(ref):
            power = r[:, 2]
            sel = power >= np.quantile(power, 0.85)
            short = x[:, :, :, 4 * j : 4 * j + 4].transpose(0, 2, 1, 3)
            z, w = separate(nets, gate, short.reshape(-1, 9, 4))
            est = {k: vector(val.reshape(-1, 4, 4), G) for k, val in z.items()}
            d = short - short.mean(-1, keepdims=True)
            lag = (d[:, :, :, 1:] * d[:, :, :, :-1].conj()).sum((2, 3))
            est["Pool"] = np.angle(lag) @ np.linalg.pinv(G).T
            est["Zero"] = np.zeros_like(r[:, :2])

            def score(mask):
                return {
                    k: float(np.sqrt(np.mean(np.sum((v[mask] - r[mask, :2]) ** 2, 1))))
                    for k, v in est.items()
                }

            rows.append(
                dict(
                    file=key,
                    frame=4 * j,
                    weight=float(w.reshape(-1, 4)[sel].mean()),
                    high=score(sel),
                    all=score(slice(None)),
                    rest=score(~sel),
                )
            )
    return rows


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    regimes = ["Shared", "Boundary", "Independent"]
    for i, (tag, c) in enumerate(
        zip(
            ["Pixel", "Patch", "Half", "Adaptive", "Pool"],
            ["#355977", "#c67a38", "#9284a9", "#008375", "#95445d"],
        )
    ):
        if i < 4:
            ax[0].bar(
                np.arange(3) + 0.19 * (i - 1.5),
                [
                    np.mean([z["nmse"][tag] for z in r["phantom"] if z["regime"] == k])
                    for k in regimes
                ],
                0.18,
                color=c,
            )
        for a, k in zip(ax[1:], ["Acq0", "Acq1"]):
            y = [z["high"][tag] for z in r["waterloo"] if z["file"] == k]
            a.plot(np.arange(0, 96, 4), y, color=c, label=tag, lw=1.6)
            a.set(xlabel="First frame of packet", ylabel="Vector RMSE (m/s)")
    ax[0].set(xticks=range(3), xticklabels=regimes, ylabel="Mean flow NMSE")
    axes_max = max(a.get_ylim()[1] for a in ax[1:])
    for a in ax[1:]:
        a.set_ylim(0, axes_max)
    for a, k in zip(
        ax, ["A   Matched central signal", "B   Waterloo Acq0", "C   Waterloo Acq1"]
    ):
        a.spines[["right", "top"]].set_visible(False)
        a.set_title(k, loc="left", weight="bold", fontsize=11)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(OUT / "local_mix.png", dpi=165)


def main(folder):
    train, test = read(folder)
    nets = [learn(train, i) for i in SEEDS]
    gate = fit_gate(train, nets)
    r = dict(phantom=phantom(nets, gate, test), waterloo=water(nets, gate, folder))
    (OUT / "local_mix.json").write_text(json.dumps(r, indent=2, allow_nan=False))
    plot(r)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
