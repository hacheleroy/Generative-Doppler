"""Learn a conditional IQ distribution with no velocity teachers."""

from pathlib import Path
import json, sys, math
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from optical_bias import (
    iq,
    positions,
    RADIUS,
    TRAIN,
    TEST,
    HOLDOUT,
    patches,
    sites,
    maps,
)


def normalize(u):
    # Batches of patches. Pool nine spatial locations, never the two views.
    x = torch.as_tensor(u, dtype=torch.cdouble).transpose(1, 2).reshape(-1, 9, 8)
    return x / x[..., :4].abs().square().mean((1, 2), keepdim=True).sqrt().clamp_min(
        1e-14
    )


def features(x):
    if x.shape[-1] != 4:
        raise ValueError("only four echoes can enter the encoder")
    out = []
    for y in (x, x - x.mean(-1, keepdim=True)):
        for k in (1, 2, 3):
            a, b = y[..., k:], y[..., :-k]
            z = (a * b.conj()).sum((1, 2)) / (
                a.norm(dim=(1, 2)) * b.norm(dim=(1, 2))
            ).clamp_min(1e-12)
            out.extend([z.real, z.imag])
    return torch.stack(out, 1)


def kernel(power, freq, width):
    i = torch.arange(8, device=freq.device)
    lag = i[:, None] - i
    return power[:, None, None] * torch.exp(
        1j * freq[:, None, None] * lag - width[:, None, None] * lag.abs()
    )


class Echo(nn.Module):
    def __init__(self, two):
        super().__init__()
        self.two = two
        self.net = nn.Sequential(
            nn.Linear(12, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 7 if two else 4),
        ).double()

    def forward(self, x):
        p = self.net(features(x))
        power = torch.nn.functional.softplus(p[:, :3]) + 1e-5
        freq = torch.pi * p[:, 3].tanh()
        if self.two:
            blood = kernel(power[:, 0], freq, 0.04 + 1.96 * p[:, 4].sigmoid())
            tissue = kernel(
                power[:, 1], 0.2 * p[:, 5].tanh(), 0.0001 + 0.0399 * p[:, 6].sigmoid()
            )
        else:
            blood = kernel(power[:, 0], freq, 0.0001 + 2 * p[:, 1].sigmoid())
            tissue = torch.zeros_like(blood)
        noise = power[:, 2, None, None] * torch.eye(8)
        return blood + tissue + noise, freq, blood, tissue


def draw_components(model, x, n=1):
    """Draw blood, tissue and noise conditional on four measured IQ values.

    Return shape (samples, batch, component, time, pixel). The component
    sum at times 0 through 3 equals the input by construction.
    """
    if not model.two:
        raise ValueError("two kernels required")
    k, _, b, t = model(x)
    cov = torch.stack([b, t, k - b - t], 1)
    eps = torch.randn(n, len(x), 3, 8, x.shape[1], dtype=k.dtype, device=k.device)
    prior = torch.linalg.cholesky(cov) @ eps
    err = x.transpose(1, 2) - prior.sum(2)[:, :, :4]
    delta = torch.linalg.solve(k[:, :4, :4], err)
    return prior + cov[..., :4] @ delta[:, :, None]


def condition(k, x):
    cross = k[:, 4:, :4]
    gain = torch.linalg.solve(k[:, :4, :4], cross.mH).mH
    return gain @ x.transpose(1, 2), k[:, 4:, 4:] - gain @ cross.mH


def score(model, y):
    x = y[..., :4]
    k, f, _, _ = model(x)
    mean, c = condition(k, x)
    L = torch.linalg.cholesky(c)
    e = y[..., 4:].transpose(1, 2) - mean
    v = torch.linalg.solve_triangular(L, e, upper=False)
    nll = (
        math.log(math.pi)
        + 2 * L.diagonal(dim1=1, dim2=2).real.log().mean(1)
        + v.abs().square().mean((1, 2))
    )
    r2 = e.abs().square() / c.diagonal(dim1=1, dim2=2).real[:, :, None]
    return nll, e.abs().square(), (r2 < math.log(10)).double(), f


def fit(y, two, seed):
    torch.manual_seed(seed)
    model = Echo(two)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    for i in range(600):
        batch = y[torch.randint(len(y), (96,))]
        loss = score(model, batch)[0].mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
    return model.eval()


def twente(root, p, k, labels=False):
    data = np.load(root / f"ensemble{p}_{k}.npz")
    u = np.concatenate(np.split(data["u"], 8, axis=-1))
    if not labels:
        return u
    xy = positions()
    angle = torch.Tensor(np.arctan2(xy[:, 0], xy[:, 1] + 1000 * RADIUS))
    F = iq.matrix(iq.instrument(49, "fixed"), angle).double().numpy()
    ok = data["ok"][::2]
    n = ok.sum(1)
    v = (data["vel"][::2] * ok[..., None]).sum(1) / n.clip(1)[..., None]
    return u, np.tile(F, (8, 1, 1)), v.reshape(-1, 2), n.ravel() >= 2


def water(root, key, i):
    data = np.load(root / (key + "beams.npz"))
    start = [0, 64, 80][i]
    g, u = patches(data["y"][:, [0, 3], start : start + 8])
    F = data["matrix"][[0, 3]] / 1000
    grid, _, _ = sites(root, key, i)
    # All sites for predictive IQ. The historical power mask is for velocity scoring only.
    v, _ = maps(root, key)
    return u, F, v[i, g] * 1000, np.isin(g, grid)


@torch.no_grad()
def audit(models, u, F, v, keep):
    y = normalize(u)
    energy = y[..., 4:].abs().square().sum()
    row = dict(n=len(u), labels=int(keep.sum()))

    def mse(f):
        proj = f.reshape(-1, 2).numpy()
        speed = np.einsum("...ij,...j->...i", np.linalg.inv(F), proj)
        return float(((speed[keep] - v[keep]) ** 2).sum(1).mean())

    x = y[..., :4]
    for name, h in [("Raw", x), ("Centered", x - x.mean(-1, keepdim=True))]:
        row[name] = dict(mse=mse((h[..., 1:] * h[..., :-1].conj()).sum((1, 2)).angle()))
    row["Persistence"] = dict(
        nmse=float(((y[..., 4:] - x[..., -1:]).abs() ** 2).sum() / energy)
    )
    for name, model in models.items():
        a, e, c, f = score(model, y)
        row[name] = dict(
            nll=float(a.mean()),
            nmse=float(e.sum() / energy),
            coverage=float(c.mean()),
            mse=mse(f),
            by_lag=e.mean((0, 2)).tolist(),
        )
    return row


def run(root):
    train = normalize(
        np.concatenate([twente(root, p, k) for p in (80, 120) for k in TRAIN])
    )
    groups = {"Twente": {str(k): twente(root, 160, k, True) for k in TEST}}
    for name, keys in [("Waterloo", HOLDOUT), ("Development", ("Acq0", "Acq1"))]:
        groups[name] = {
            key + "-" + str(i): water(root, key, i) for key in keys for i in [1, 2]
        }
    records = []
    for seed in [690, 691, 692]:
        models = {
            name: fit(train, two, seed) for name, two in [("One", False), ("Two", True)]
        }
        for name, group in groups.items():
            for key, inputs in group.items():
                records.append(
                    dict(seed=seed, group=name, key=key, **audit(models, *inputs))
                )
        print(seed, flush=True)
    (iq.OUT / "missing_iq.json").write_text(json.dumps(records, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    tags = ["Raw", "Centered", "Persistence", "One", "Two"]
    colors = ["#858997", "#a084ab", "#607da4", "#bf773e", "#007963"]
    for i, name in enumerate(groups):
        rows = [r for r in records if r["group"] == name]

        def avg(tag, k, part):
            if k == "mse":
                return np.sqrt(
                    np.average(
                        [r[tag][k] for r in part], weights=[r["labels"] for r in part]
                    )
                )
            return np.mean([r[tag][k] for r in part])

        print(name, sum(r["labels"] for r in rows) // 3, sum(r["n"] for r in rows) // 3)
        for tag in tags:
            print(
                tag,
                {k: round(avg(tag, k, rows), 5) for k in rows[0][tag] if k != "by_lag"},
            )
        for a, k, title, which in zip(
            ax,
            ["nll", "nmse", "mse"],
            ["Missing IQ (nats / echo)", "Missing IQ NMSE", "Vector RMSE (mm/s)"],
            [[3, 4], [2, 3, 4], [0, 1, 3, 4]],
        ):
            for j, t in enumerate(which):
                tag = tags[t]
                loc = i + 0.19 * (j - (len(which) - 1) / 2)
                a.bar(
                    loc,
                    avg(tag, k, rows),
                    0.18,
                    color=colors[t],
                    label=tag if i == 0 else None,
                )
                if tag in models:
                    vals = [
                        avg(tag, k, [r for r in rows if r["seed"] == s])
                        for s in [690, 691, 692]
                    ]
                    a.scatter(
                        loc + np.arange(-1, 2) * 0.035, vals, color="#243147", s=9
                    )
                    print(k, tag, np.round(vals, 4))
            a.set(
                xticks=range(3), xticklabels=["Twente", "Waterloo", "Dev."], title=title
            )
            a.spines[["top", "right"]].set_visible(False)
    ax[1].set_yscale("log")
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(color=c, label=t) for c, t in zip(colors, tags)],
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(iq.OUT / "missing_iq.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
