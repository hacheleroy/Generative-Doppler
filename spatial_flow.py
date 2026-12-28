"""Estimate one four-echo flow component with spatially pooled IQ information."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from injected_flow import complex_noise, auc, OUT, power
from short_transfer import tubes

TUBES = ["4 mm", "2 mm"]
SEEDS = [482, 483, 484]


def patches(x, mask):
    z, u = np.where(mask)
    ok = (z > 0) & (z < x.shape[0] - 1) & (u > 0) & (u < x.shape[1] - 1)
    dz, du = np.mgrid[-1:2, -1:2].reshape(2, 9)
    return x[z[ok, None] + dz, u[ok, None] + du].astype(complex)


def read(folder):
    train = []
    test = {}
    for start in [0, 18000]:
        for k, x, m, *_ in tubes(folder, start):
            col = np.arange(x.shape[1])
            if not start:
                a = patches(x, m & (col < 43))
                train.extend(a[:, :, j : j + 4] for j in range(0, 64, 16))
            a = patches(x, m & (col >= 53))
            test[k, start] = np.concatenate(
                [a[:, :, j : j + 4] for j in range(80, 144, 16)]
            )
    return np.concatenate(train), test


def add(t, g, db=None, coherent=True):
    n = len(t)
    shape = (n, 1 if coherent else 9)
    w = g.uniform(-0.9, 0.9, shape) * np.pi
    r = g.uniform(0.82, 0.97, shape)
    b = complex_noise(g, t.shape)
    for j in range(1, 4):
        b[:, :, j] = (
            r * np.exp(1j * w) * b[:, :, j - 1] + np.sqrt(1 - r * r) * b[:, :, j]
        )
    p = (
        10 ** g.uniform(-3, 0, n) * (g.random(n) > 0.2)
        if db is None
        else 10 ** (db / 10)
    )
    return b * np.sqrt(p * np.mean(abs(t) ** 2, (1, 2)))[:, None, None]


def features(x, spatial):
    # The central pixel is always observed. The ablation duplicates it to
    # keep the network and input dimensions fixed without using its neighbors.
    c = x[:, 4]
    y = x if spatial else x[:, 4:5]
    d = y - y.mean(2, keepdims=True)
    cov = (d.transpose(0, 2, 1) @ d.conj()) / y.shape[1]
    var = np.mean(abs(d) ** 2, (1, 2)).clip(1e-20)
    cov = (cov / var[:, None, None]).reshape(len(x), 16)
    center = c - c.mean(1, keepdims=True)
    amp = np.sqrt(power(center)).clip(1e-12)
    scale = amp * np.exp(1j * np.angle(c[np.arange(len(x)), abs(c).argmax(1)]))
    u = center / scale[:, None]
    f = np.c_[
        u.real, u.imag, np.log(amp**2 / power(c).clip(1e-20) + 1e-8), cov.real, cov.imag
    ]
    return torch.Tensor(f), center, scale[:, None]


def learn(train, seed, steps=1100):
    # Identical batches and initial parameters for the two inputs.
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    nets = [
        nn.Sequential(
            nn.Linear(41, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 12),
        )
        for _ in range(2)
    ]
    nets[1].load_state_dict(nets[0].state_dict())
    opt = torch.optim.AdamW(nn.ModuleList(nets).parameters(), lr=0.002)
    for _ in range(steps):
        t = train[g.integers(len(train), size=192)]
        b = add(t, g)
        opt.zero_grad()
        for i, net in enumerate(nets):
            f, d, s = features(t + b, i)
            target = torch.as_tensor((b[:, 4] - d) / s, dtype=torch.cfloat)
            a, h, v = net(f).chunk(3, 1)
            v = v.clamp(-6, 5)
            err = abs(torch.complex(a, h) - target).square()
            (err + 0.1 * (v + err * (-v).exp())).mean().backward()
        opt.step()
    return nets


@torch.no_grad()
def distribution(net, x, spatial):
    f, d, s = features(x, spatial)
    a, h, v = net(f).chunk(3, 1)
    return (
        d + s * torch.complex(a, h).numpy(),
        abs(s) ** 2 * v.clamp(-6, 5).exp().numpy(),
    )


def estimate(nets, x):
    shuffled = x[np.random.default_rng(945).permutation(len(x))].copy()
    shuffled[:, 4] = x[:, 4]
    c = x[:, 4]
    out = {"Mean": c - c.mean(1, keepdims=True)}
    for tag, i, z in [("Pixel", 0, x), ("Patch", 1, x), ("Shuffled", 1, shuffled)]:
        out[tag] = np.mean([distribution(pair[i], z, i)[0] for pair in nets], axis=0)
    # Remove the dominant local space-time singular component.
    v = np.linalg.eigh(x.conj().transpose(0, 2, 1) @ x)[1][:, :, -1]
    out["SVD"] = c - (c * v).sum(1, keepdims=True) * v.conj()
    return out


def resolve(nets, test):
    rows = {}
    g = np.random.default_rng(120)
    for k in TUBES:
        t = test[k, 0]
        scores = []
        for start in [0, 18000]:
            x = test[k, start]
            scores.append(
                {
                    key: power(b) / power(x[:, 4]).clip(1e-20)
                    for key, b in estimate(nets, x).items()
                }
            )
        # A within-clip shuffle preserves acquisition state. Pool both clips
        # before shuffling to remove that source of information as well.
        full = np.concatenate([test[k, 0], test[k, 18000]])
        assert len(full) == 2 * len(t)
        blind = estimate(nets, full)["Shuffled"]
        for j, r in enumerate(
            np.split(power(blind) / power(full[:, 4]).clip(1e-20), 2)
        ):
            scores[j]["BlindShuffle"] = r
        data = []
        centers = {}
        for coh in [True, False]:
            for db in [-30, -20, -10, 0]:
                b = add(t, g, db, coh)
                if coh:
                    centers[db] = b[:, 4].copy()
                else:
                    b[:, 4] = centers[db]
                y = b[:, 4]
                nmse = {
                    tag: np.sum(power(r - y)) / np.sum(power(y))
                    for tag, r in estimate(nets, t + b).items()
                }
                data.append(dict(coherent=coh, db=db, nmse=nmse))
        rows[k] = dict(
            count=len(t),
            injected=data,
            auc={key: auc(scores[1][key], scores[0][key]) for key in scores[0]},
        )
    return rows


def water(nets, folder):
    from water_vectors import maps, vector, filtered

    out = []
    for key in ["Acq0", "Acq1"]:
        a = np.load(folder / (key + "beams.npz"))
        grid = a["y"].reshape(25, 25, 4, -1)
        G = a["matrix"]
        m = np.ones((25, 25), bool)
        x = patches(grid, m)
        v, p = maps(folder, key)
        for frame, j in [(64, 1), (80, 2)]:
            power_map = p[j].reshape(25, 25)[1:-1, 1:-1].flatten()
            ref = v[j].reshape(25, 25, 2)[1:-1, 1:-1].reshape(-1, 2)
            sel = power_map >= np.quantile(power_map, 0.85)
            short = x[:, :, :, frame : frame + 4].transpose(0, 2, 1, 3)
            z = estimate(nets, short.reshape(-1, 9, 4))
            est = {k: vector(val.reshape(-1, 4, 4), G) for k, val in z.items()}
            d = short - short.mean(-1, keepdims=True)
            lag = (d[:, :, :, 1:] * d[:, :, :, :-1].conj()).sum((2, 3))
            est["PooledLag"] = np.angle(lag) @ np.linalg.pinv(G).T
            est["Long"] = vector(filtered(x[:, 4, :, 32:96]), G)
            est["Zero"] = np.zeros_like(ref)

            def rmse(mask):
                return {
                    k: float(np.sqrt(np.mean(np.sum((y[mask] - ref[mask]) ** 2, 1))))
                    for k, y in est.items()
                }

            out.append(
                dict(
                    file=key,
                    frame=frame,
                    sites=int(sel.sum()),
                    lumen=rmse(sel),
                    all=rmse(np.ones_like(sel)),
                )
            )
    return out


def main(folder):
    train, test = read(folder)
    nets = []
    for seed in SEEDS:
        nets.append(learn(train, seed))
        print(seed, len(train), flush=True)
    result = dict(train=len(train), seeds=SEEDS, phantom=resolve(nets, test))
    print(result, flush=True)

    result["waterloo"] = water(nets, folder)
    save(result)


def save(result):
    (OUT / "spatial_flow.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    names = ["Mean", "Pixel", "Patch", "Shuffled", "SVD", "PooledLag"]
    for i, (tag, c) in enumerate(
        zip(names, ["#385775", "#bd7336", "#008373", "#947ba0", "#6d7980", "#893750"])
    ):
        if i < 5:
            for j, k in enumerate(TUBES):
                r = result["phantom"][k]["injected"][:4]
                ax[j].plot(
                    [a["db"] for a in r],
                    [a["nmse"][tag] for a in r],
                    "-o",
                    color=c,
                    ms=4,
                )
                ax[j].set(yscale="log", xlabel="Added power (dB)", ylabel="Flow NMSE")
        ax[2].bar(
            np.arange(4) + 0.14 * (i - 2.5),
            [r["lumen"][tag] for r in result["waterloo"]],
            0.135,
            color=c,
            label=tag,
        )
    ax[2].set(
        xticks=range(4),
        xticklabels=["0 / 64", "0 / 80", "1 / 64", "1 / 80"],
        ylabel="Vector RMSE (m/s)",
        xlabel="Recording / frame",
    )
    fig.legend(loc="outside lower center", ncol=6, frameon=False, fontsize=9)
    for a, title in zip(
        ax,
        [
            "A   Injections, 4 mm",
            "B   Injections, 2 mm",
            "C   Frozen transfer to Waterloo",
        ],
    ):
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    fig.savefig(OUT / "spatial_flow.png", dpi=165)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
