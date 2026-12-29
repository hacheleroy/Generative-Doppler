"""Differentiate a four-pulse IQ simulator and train conditional velocity densities."""

import json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt

OUT = Path("results/generative")
SEEDS = [5400, 5401, 5402]


def instrument(n, mode):
    # MHz, m/s, milliseconds, degrees, lateral and axial Gaussian widths (mm),
    # nominal tissue amplitude, receiver noise and still-tissue drift.
    fixed = torch.tensor([3.378, 1509.6, 4.0, 10.0, 0.72, 0.35, 1.0, 0.08, 0.0])
    if mode == "fixed":
        return fixed.expand(n, -1)
    lo = torch.tensor([2.5, 1450.0, 2.5, 7.0, 0.42, 0.22, 0.0, 0.02, -1.5])
    hi = torch.tensor([4.5, 1600.0, 5.0, 14.0, 1.05, 0.60, 3.0, 0.24, 1.5])
    if mode == "shift":
        lo = torch.tensor([4.6, 1500.0, 1.7, 14.0, 0.3, 0.15, 3.0, 0.22, -2.0])
        hi = torch.tensor([5.2, 1580.0, 2.4, 17.0, 0.46, 0.24, 4.0, 0.30, 2.0])
    return lo + (hi - lo) * torch.rand(n, 9)


def matrix(params, theta):
    f, c, dt, b = params[:, :4].T
    beta = torch.deg2rad(b[:, None]) * params.new_tensor([-1.0, 1.0])
    a = theta[:, None]
    return (
        -2
        * torch.pi
        * (f * dt / c)[:, None, None]
        * torch.stack([a.sin() + (a + beta).sin(), a.cos() + (a + beta).cos()], 2)
    )


def random_inputs(n, s=12):
    return (
        torch.rand(n, 9, s, 2) * 4 - 2,
        torch.randn(n, 9, s, dtype=torch.cfloat),
        torch.randn(n, 9, 2, 1, dtype=torch.cfloat),
        torch.randn(n, 9, 2, 4, dtype=torch.cfloat),
    )


def simulate(v, G, params, theta, latent):
    # v in mm/s, affine local velocity gradient G in 1/s. Nine patch sites.
    pts, amp, tissue, noise = latent
    F = matrix(params, theta)
    spacing = params[:, 4:6, None].transpose(1, 2)
    offsets = torch.cartesian_prod(*[v.new_tensor([-0.75, 0.0, 0.75])] * 2)
    x0 = pts * spacing[:, None]
    x = x0
    signal = []
    for j in range(4):
        phase = torch.einsum(
            "bvd,bpsd->bpsv", F, (x - x0) * 1000 / params[:, None, None, 2:3]
        )
        window = torch.exp(-0.5 * ((x / spacing[:, None]) ** 2).sum(-1))
        blood = ((amp * window)[..., None] * torch.exp(1j * phase)).sum(2) / np.sqrt(
            pts.size(2) * 0.19
        )
        stationary = (
            tissue[..., 0]
            * params[:, None, 6:7]
            * torch.exp(1j * j * F[:, None, :, 1] * params[:, None, 8:9])
        )
        signal.append(blood + stationary)
        velocity = v[:, None, None] + torch.einsum(
            "bij,bpsj->bpsi", G, x + offsets[None, :, None]
        )
        x = x + velocity * params[:, None, None, 2:3] / 1000
    return torch.stack(signal, -1) + params[:, None, None, 7:8] * noise


def features(iq, F):
    if iq.shape[1:] != (9, 2, 4):
        raise ValueError("Four pulses required")
    pieces = []
    for u in [iq, iq - iq.mean(-1, keepdim=True)]:
        for j in [1, 2, 3]:
            a, b = u[..., j:], u[..., :-j]
            r = (a * b.conj()).sum((1, 3)) / torch.sqrt(
                (a.abs() ** 2).sum((1, 3)) * (b.abs() ** 2).sum((1, 3))
            ).clamp_min(1.0e-10)
            pieces.extend([r.real, r.imag, r.abs()])
    return torch.cat(pieces + [F.flatten(1)], 1)


def dataset(mode, n):
    X = []
    Y = []
    for j in range(0, n, 256):
        b = min(n - j, 256)
        v = (2 * torch.rand(b, 2) - 1) * torch.tensor([165.0, 85.0])
        shear = torch.randn(b, 2, 2) * 9
        theta = torch.rand(b) * 0.6 - 0.5
        p = instrument(b, mode)
        u = simulate(v, shear, p, theta, random_inputs(b))
        X.append(features(u, matrix(p, theta)))
        Y.append(v)
    return torch.cat(X), torch.cat(Y)


class Posterior(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("mean", x.mean(0))
        self.register_buffer("sd", x.std(0).clamp_min(0.005))
        self.net = nn.Sequential(
            nn.Linear(x.size(1), 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, 30),
        )

    def forward(self, x):
        a = self.net(((x - self.mean) / self.sd).clamp(-5, 5)).view(len(x), 6, 5)
        return (
            a[:, :, 0].log_softmax(1),
            a[:, :, 1:3] * 100,
            torch.exp(2 * a[:, :, 3:].tanh()) * 36,
        )


def logprob(w, m, s, y):
    return torch.logsumexp(
        w
        - (
            0.5 * ((m - y[:, None]) / s).square() + s.log() + 0.5 * np.log(2 * np.pi)
        ).sum(-1),
        1,
    )


def train(mode, seed):
    torch.manual_seed(seed)
    x, y = dataset(mode, 16384)
    model = Posterior(x)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for _ in range(24):
        for i in torch.randperm(len(x)).split(512):
            loss = -logprob(*model(x[i]), y[i]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def score(model, x, y):
    w, m, s = model(x)
    pred = (w.exp()[..., None] * m).sum(1)
    pit = (w.exp()[..., None] * torch.special.ndtr((y[:, None] - m) / s)).sum(1)
    return dict(
        n=len(x),
        rmse=float((pred - y).square().sum(1).mean().sqrt()),
        nll=float(-logprob(w, m, s, y).mean() / 2),
        coverage=float(((pit >= 0.1) & (pit <= 0.9)).float().mean()),
        zero=float(y.square().sum(1).mean().sqrt()),
    )


def twente(folder, pump):
    from registered_flow import positions, RADIUS

    d = np.load(folder / f"ensemble{pump}_448.npz")
    pos = positions()
    th = torch.tensor(
        np.arctan2(pos[:, 0], pos[:, 1] + 1000 * RADIUS), dtype=torch.float32
    )
    F = matrix(instrument(49, "fixed"), th)
    u = torch.tensor(d["u"], dtype=torch.cfloat)
    x = torch.stack([features(u[..., j : j + 4], F) for j in range(0, 64, 4)])
    valid = d["ok"].sum(1)
    y = (d["vel"] * d["ok"][..., None]).sum(1) / valid.clip(1)[..., None]
    return x[valid > 0], torch.Tensor(y[valid > 0])


def run(root):
    torch.set_num_threads(1)
    torch.manual_seed(5454)
    data = {t: dataset(t, 3072) for t in ["fixed", "random", "shift"]}
    out = dict(synthetic=[], twente=[])
    models = []
    for seed in SEEDS:
        for mode in ["fixed", "random"]:
            net = train(mode, seed)
            models.append((seed, mode, net))
            for tag, (x, y) in data.items():
                out["synthetic"].append(
                    dict(seed=seed, mode=mode, target=tag, **score(net, x, y))
                )
            print(seed, mode, out["synthetic"][-3:], flush=True)
    for p in [80, 120, 160]:
        x, y = twente(root, p)
        for seed, mode, net in models:
            out["twente"].append(
                dict(seed=seed, mode=mode, target=p, **score(net, x, y))
            )
    (OUT / "iq_sbi.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (mode, c) in enumerate(zip(["fixed", "random"], ["#47659b", "#007a68"])):
        for i, (tag, key) in enumerate(
            [("synthetic", "rmse"), ("twente", "rmse"), ("twente", "coverage")]
        ):
            tags = ["fixed", "random", "shift"] if i == 0 else [80, 120, 160]
            a = [
                [r[key] for r in out[tag] if r["target"] == p and r["mode"] == mode]
                for p in tags
            ]
            ax[i].bar(
                np.arange(3) + (j - 0.5) * 0.37,
                np.mean(a, 1),
                yerr=np.std(a, 1),
                width=0.36,
                color=c,
                label=mode.capitalize(),
            )
            ax[i].set(xticks=range(3), xticklabels=tags)
    for i, (tag, tags) in enumerate(
        [("synthetic", ["fixed", "random", "shift"]), ("twente", [80, 120, 160])]
    ):
        Z = [next(r["zero"] for r in out[tag] if r["target"] == p) for p in tags]
        ax[i].hlines(
            Z,
            np.arange(3) - 0.4,
            np.arange(3) + 0.4,
            color="#bb4c1b",
            lw=2,
            label="Zero velocity",
        )
    ax[2].axhline(0.8, color=".3", ls="--", lw=1)
    ax[2].set_ylim(0, 1.05)
    for i, (a, t) in enumerate(
        zip(
            ax,
            [
                "Simulation RMSE (mm/s)",
                "Twente RMSE (mm/s)",
                "Twente marginal coverage",
            ],
        )
    ):
        a.set_title(t, fontsize=11)
        a.set_xlabel("Test distribution" if i == 0 else "Pump setting (V)")
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(OUT / "iq_sbi.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
