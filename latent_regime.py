"""One continuous regime coordinate from four echoes, with frozen external transfer."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from scipy.stats import f
from blood_dynamics import load, iq, LAGS, PUMPS, TEST, TRAIN, hi
from registered_flow import positions, RADIUS, steering, DT
from water_vectors import maps
from joint_paths import evaluate, DF

TAGS = ["Local", "Latent", "Clamped"]
SEEDS = [5301, 5302, 5303]


def patch(u):
    if u.shape[1:] != (9, 2, 4):
        raise ValueError("Two views, nine sites and four echoes required")
    features = []
    for j in [1, 2, 3]:
        a, b = u[..., j:], u[..., :-j]
        z = (a * b.conj()).sum((1, 3)) / np.sqrt(
            (abs(a) ** 2).sum((1, 3)) * (abs(b) ** 2).sum((1, 3))
        ).clip(1.0e-20)
        features.extend([z.real, z.imag, abs(z)])
    return np.concatenate(features, axis=1)


def inputs(packets):
    n = len(packets[0])
    side = int(np.sqrt(n))
    z, x = np.mgrid[-1 : 1 : complex(side), -1 : 1 : complex(side)]
    a = np.stack([patch(u) for u in packets])
    pos = np.broadcast_to(np.stack([x.ravel(), z.ravel()], -1), (*a.shape[:2], 2))
    return np.concatenate([pos, a], -1), np.concatenate([a.mean(1), a.std(1)], -1)


def twente(root, p, t):
    u = iq(root, p, t)
    r = load(root, p, t)
    x, g = inputs([u[..., 4 * j : 4 * j + 4] for j in range(8)])
    k = np.arange(8)[:, None] + LAGS
    y = r["y"][k].transpose(0, 2, 1, 3).reshape(8, 49, 8)
    mask = np.repeat(r["ok"][k].transpose(0, 2, 1), 2, -1)
    return x, g, y, mask


def water(root, k):
    src = np.load(root / (k + "beams.npz"))
    u = src["y"][:, [0, 3]].reshape(25, 25, 2, 96)
    a = np.pad(u, ((1, 1), (1, 1), (0, 0), (0, 0)), mode="edge")
    b = np.stack(
        [a[j : j + 25, i : i + 25] for j in range(3) for i in range(3)], 2
    ).reshape(625, 9, 2, 96)
    x, g = inputs([b[..., j : j + 4] for j in [32, 64, 80]])
    # Match the two *unwrapped* nominal phase increments using scanner metadata.
    pos = positions().reshape(7, 7, 2)
    xx, zz = np.meshgrid(
        np.linspace(pos[0, 0, 0], pos[0, -1, 0], 25),
        np.linspace(pos[0, 0, 1], pos[-1, 0, 1], 25),
    )
    theta = np.arctan2(xx.ravel(), zz.ravel() + 1000 * RADIUS)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.stack([c, -s, s, c], 1).reshape(625, 2, 2)
    A = np.linalg.solve(src["matrix"][[0, 3]], steering(3.378e6, 1509.6, DT)) @ rot
    return x, g, A


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(36, 12), nn.SiLU(), nn.Linear(12, 1), nn.Tanh()
        )
        self.decode = nn.Sequential(nn.Linear(21, 24), nn.SiLU(), nn.Linear(24, 32))

    def forward(self, x, g, enabled=True):
        z = self.encode(g) * float(enabled)
        u = self.decode(torch.cat([x, z[:, None].expand(*x.shape[:2], 1)], -1))
        mu, d = u[..., :8], u[..., 8:16]
        B = u[..., 16:].unflatten(-1, (8, 2))
        return (
            mu,
            torch.diag_embed(0.01 + torch.nn.functional.softplus(d))
            + B @ B.transpose(-1, -2),
            z,
        )


def loss(m, C, y, mask):
    e = torch.where(mask, y - m, 0.0)
    A = C * (mask[..., None] & mask[..., None, :]) + torch.diag_embed((~mask).float())
    L = torch.linalg.cholesky(A)
    v = (
        torch.linalg.solve_triangular(L, e[..., None], upper=False)
        .square()
        .sum((-1, -2))
    )
    k = mask.sum(-1)
    return (
        L.diagonal(dim1=-1, dim2=-2).log().sum(-1)
        + 0.5 * (DF + k) * torch.log1p(v / DF)
    ).sum() / k.sum()


def train(rows, seed, enabled):
    torch.manual_seed(seed)
    x, g, y, ok = map(np.concatenate, zip(*rows))
    norms = [
        (
            u.mean(axis=tuple(range(u.ndim - 1))),
            u.std(axis=tuple(range(u.ndim - 1))).clip(0.015),
        )
        for u in [x, g]
    ]
    x, g = standardize(x, g, norms)
    y = torch.Tensor(y / 50)
    ok = torch.from_numpy(ok)
    net = Model()
    optim = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.02)
    for _ in range(32):
        for j in torch.randperm(len(x)).split(16):
            m, C, z = net(x[j], g[j], enabled)
            cost = loss(m, C, y[j], ok[j])
            optim.zero_grad()
            cost.backward()
            optim.step()
    return net.eval(), norms


def standardize(x, g, norms):
    return [torch.Tensor(((u - m) / s).clip(-4, 4)) for u, (m, s) in zip([x, g], norms)]


@torch.no_grad()
def predict(model, x, g, enabled):
    net, norms = model
    m, C, z = net(*standardize(x, g, norms), enabled)
    return (
        m.numpy().astype(float) * 50,
        C.numpy().astype(float) * 2500,
        z.flatten().tolist(),
    )


def score(row, model, enabled):
    x, g, y, mask = row
    m, C, z = predict(model, x, g, enabled)
    keep = mask.sum(2) >= 4
    a = evaluate((y - m)[keep], C[keep], mask[keep], True)
    sel = mask[..., 6]
    a["rmse"] = float(np.sqrt(((y - m)[sel, 6:] ** 2).sum(1).mean()))
    a["latent"] = z
    return a


def adjust(u, target):
    # Constant bias and residual scatter learned on a separate acquisition.
    residual = (target - u).reshape(-1, 2)
    bias = residual.mean(0)
    S = np.cov(residual.T) * (DF - 2) / DF
    return bias, S


def transfer(data, ref, model, enabled, support, support_ref):
    x, g, A = data
    m, C, z = predict(model, x, g, enabled)
    y, p = ref
    high = p >= np.quantile(p, 0.85, axis=1, keepdims=True)
    results = dict(latent=z)

    def phase(B, m, C):
        return (B @ m[..., :2, None])[..., 0], B @ C[..., :2, :2] @ np.swapaxes(
            B, -1, -2
        )

    a, b, T = support
    sm, sC, _ = predict(model, a, b, enabled)
    source, _ = phase(T, sm, sC)
    raw, V1 = phase(A, m, C)
    bias, S = adjust(source, support_ref * 1000)
    center, S0 = adjust(0.0, support_ref * 1000)
    for name, u, V in [
        ("Direct", m[..., :2], C[..., :2, :2]),
        ("Phase", raw, V1),
        ("Adapt", raw + bias, V1 + S),
        ("Constant", np.broadcast_to(center, raw.shape), np.broadcast_to(S0, V1.shape)),
    ]:
        e = u - y * 1000
        r = (np.linalg.solve(V, e[..., None])[..., 0] * e).sum(-1)
        nll = (
            np.log(2 * np.pi)
            + 0.5 * np.linalg.slogdet(V)[1]
            + 0.5 * (DF + 2) * np.log1p(r / DF)
        )
        for suffix, sel in [("All", np.ones_like(high)), ("High", high)]:
            results[name + suffix] = dict(
                n=int(sel.sum()),
                rmse=float(np.sqrt((e[sel] ** 2).sum(-1).mean())),
                nll=float(nll[sel].mean() / 2),
                coverage=float((r[sel] < 2 * f.ppf(0.8, 2, DF)).mean()),
            )
    return results


def run(root):
    torch.set_num_threads(1)
    data = {(p, s): twente(root, p, s) for p in PUMPS for s in TRAIN + TEST}
    keys = ["Acq0", "Acq1"]
    external = {k: water(root, k) for k in keys}
    ref = {k: maps(root, k) for k in keys}
    out = dict(twente=[], waterloo=[])
    for left in PUMPS + [None]:
        rows = [data[p, t] for p in PUMPS if p != left for t in TRAIN]
        for seed in SEEDS:
            for tag in TAGS:
                if tag != "Clamped":
                    model = train(rows, seed, tag == "Latent")
                if left is None:
                    for k in keys:
                        out["waterloo"].append(
                            dict(
                                file=k,
                                seed=seed,
                                tag=tag,
                                **transfer(
                                    external[k],
                                    ref[k],
                                    model,
                                    tag == "Latent",
                                    external[keys[1 - keys.index(k)]],
                                    ref[keys[1 - keys.index(k)]][0],
                                )
                            )
                        )
                else:
                    for t in TEST:
                        out["twente"].append(
                            dict(
                                pump=left,
                                start=t,
                                seed=seed,
                                tag=tag,
                                **score(data[left, t], model, tag == "Latent")
                            )
                        )
            print(left, seed, flush=True)
    (hi.OUT / "latent_regime.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(zip(TAGS, ["#42649e", "#00796a", "#bf6431"])):
        u = [
            [r for r in out["twente"] if r["pump"] == p and r["tag"] == tag]
            for p in PUMPS
        ]
        ax[0].plot(
            PUMPS,
            [np.mean([r["nll"] for r in rows]) for rows in u],
            "o-",
            label=tag,
            color=c,
        )
        ax[1].plot(
            PUMPS,
            [np.mean([r["coverage"][1] for r in rows]) for rows in u],
            "o-",
            color=c,
        )
        a = [
            np.mean(
                [
                    r[name + "High"]["rmse"]
                    for r in out["waterloo"]
                    if r["file"] == k and r["tag"] == tag
                ]
            )
            for name in ["Phase", "Adapt", "Constant"]
            for k in ["Acq0", "Acq1"]
        ]
        ax[2].bar(np.arange(6) + (j - 1) * 0.25, a, width=0.245, color=c)
    for a in ax[:2]:
        a.set(xticks=PUMPS, xlabel="Excluded pump (V)")
    ax[2].set(
        xticks=range(6),
        xticklabels=["P0", "P1", "A0", "A1", "C0", "C1"],
        xlabel="Phase / Adapted / Constant by file",
    )
    for a in ax[1:2]:
        a.axhline(0.8, color=".3", ls="--", lw=1)
        a.set_ylim(0, 1.05)
    for a, t in zip(
        ax,
        [
            "Twente joint NLL (nats/coordinate)",
            "Twente path coverage",
            "Waterloo high-power RMSE (mm/s)",
        ],
    ):
        a.set_title(t, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(hi.OUT / "latent_regime.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
