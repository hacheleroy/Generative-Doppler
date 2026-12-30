"""Predict tissue and advected IQ jointly from a four-echo packet on Twente."""

import json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from missing_iq import twente, TRAIN, TEST, iq
from pulse_design import PUMPS, prepare, positions

TAGS = ["Slow", "Phase", "Advect"]
DT = 0.004


def prepare_batch(u, F, y, valid):
    # The normalization scale is observed at inference.
    u = torch.as_tensor(u, dtype=torch.cfloat)
    scale = (
        u[..., :4].abs().square().mean((1, 2, 3), keepdim=True).sqrt().clamp_min(1e-8)
    )
    x = (u / scale).reshape(-1, 3, 3, 2, 8).permute(0, 3, 4, 2, 1).reshape(-1, 2, 24, 3)
    pos = np.tile(positions(), (len(x) // 49, 1))
    pos = (pos - positions().mean(0)) / positions().std(0)
    return (
        x,
        torch.Tensor(F),
        torch.Tensor(pos),
        torch.Tensor(y),
        torch.as_tensor(valid),
    )


def features(x, pos):
    if x.shape[2] != 12:
        raise ValueError("four echoes required")
    d = x.reshape(-1, 2, 4, 9)
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    a, b = torch.triu_indices(4, 4, 1)
    c = (d[:, :, a].conj() * d[:, :, b]).sum(-1).flatten(1)
    return torch.cat([pos, c.real, c.imag], 1)


class Separation(nn.Module):
    def __init__(self, tag):
        super().__init__()
        self.tag = tag
        self.net = nn.Sequential(
            nn.Linear(26, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 7)
        )

    def forward(self, x, F, pos):
        h = self.net(features(x, pos))
        v = 100 * h[:, :2]
        t = torch.arange(8).repeat_interleave(3)
        r = torch.arange(3).repeat(8) * 0.75
        lag = t[:, None] - t
        dx = r[:, None] - r
        spatial = -F[:, :, 0, None, None] * dx / DT
        a = h[:, 2:, None, None].unsqueeze(2)
        wt, wb, noise, decay, drift = a.unbind(1)
        slow = (0.001 + wt.sigmoid()) * torch.exp(
            -0.005 * lag.abs()
            - 0.25 * (dx / 0.72) ** 2
            + 1j * (spatial + 0.12 * drift.tanh() * lag)
        )
        phase = (v[:, None] * F).sum(2)[:, :, None, None] * lag + spatial
        dist = (dx / 0.72) ** 2
        if self.tag == "Advect":
            axial = -F.mean(1)
            axial = axial / axial.norm(dim=1, keepdim=True)
            disp = v[:, :, None, None] * DT * lag
            diff = torch.stack([dx, torch.zeros_like(dx)]) - disp
            along = (diff * axial[:, :, None, None]).sum(1, keepdim=True)
            dist = (diff.square().sum(1, keepdim=True) - along.square()) / 0.72**2 + (
                along / 0.35
            ) ** 2
        flow = wb.sigmoid() * torch.exp(
            1j * phase - 0.25 * dist - (0.04 + 0.95 * decay.sigmoid()) * lag.abs()
        )
        if self.tag == "Slow":
            flow = flow * 0
        white = (0.025 + noise.sigmoid()) * torch.eye(24)
        return slow, flow, white, v


def predict(parts, x):
    slow, flow, white, v = parts
    K = slow + flow + white
    H = torch.linalg.solve(K[:, :, :12, :12], K[:, :, :12, 12:])
    coef = torch.linalg.solve(K[:, :, :12, :12], x)
    tissue = slow[:, :, 12:, :12] @ coef
    blood = flow[:, :, 12:, :12] @ coef
    cov = K[:, :, 12:, 12:] - K[:, :, 12:, :12] @ H
    return tissue, blood, cov, v


def scores(model, batch):
    x, F, pos, y, valid = batch
    past, future = x[:, :, :12], x[:, :, 12:]
    t, b, c, v = predict(model(past, F, pos), past)
    e = future - t - b
    # Conditional proper complex Gaussian. Rows share a covariance per view.
    q = (e.conj() * torch.linalg.solve(c, e)).real.sum((1, 2, 3))
    nll = (q + 3 * torch.linalg.slogdet(c)[1].sum(1)) / 72 + np.log(np.pi)

    def energy(u):
        return u.abs().square().mean((1, 2, 3))

    return dict(
        bits=nll / np.log(2),
        mse=energy(e),
        slow_only=energy(future - t),
        flow_only=energy(future - b),
        power=energy(future),
        tissue=energy(t),
        blood=energy(b),
        sq=((y - v) ** 2).sum(1),
        valid=valid,
    )


def train(batch, tag):
    torch.manual_seed(79)
    net = Separation(tag)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    for _ in range(320):
        idx = torch.randint(len(batch[0]), (64,))
        s = scores(net, [x[idx] for x in batch])
        loss = s["bits"].mean() + s["sq"][s["valid"]].mean() / 2500
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
        optimizer.step()
    return net.eval()


@torch.no_grad()
def evaluate(net, batch):
    scores_all = scores(net, batch)
    valid = scores_all.pop("valid")
    err = scores_all.pop("sq")
    return dict(
        n=int(valid.sum()),
        rmse=float(err[valid].mean().sqrt()),
        **{k: float(v.mean()) for k, v in scores_all.items()},
    )


def run(root):
    torch.set_num_threads(1)
    bank = {}
    for p in PUMPS:
        for k in TRAIN + TEST:
            if not (root / f"ensemble{p}_{k}.npz").exists():
                prepare(root, p, k)
            bank[p, k] = prepare_batch(*twente(root, p, k, True))

    def combine(pumps, starts):
        return [torch.cat(a) for a in zip(*(bank[p, k] for p in pumps for k in starts))]

    records = []
    for p in PUMPS:
        source = combine([q for q in PUMPS if q != p], TRAIN)
        test = combine([p], TEST)
        for tag in TAGS:
            net = train(source, tag)
            summary = evaluate(net, test)
            print(p, tag, summary, flush=True)
            records.append(
                dict(
                    pump=p,
                    model=tag,
                    summary=summary,
                    windows=[evaluate(net, bank[p, k]) for k in TEST],
                )
            )
    (iq.OUT / "separated_echo.json").write_text(json.dumps(records, allow_nan=False))
    plot(records)


def plot(records):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    xs = np.arange(3)
    for j, (tag, color) in enumerate(zip(TAGS, ["#607997", "#c28145", "#087865"])):
        data = [r["summary"] for r in records if r["model"] == tag]
        for b, key, title in zip(
            ax[:2], ["bits", "rmse"], ["Future loss (bits / IQ)", "Optical RMSE (mm/s)"]
        ):
            b.bar(
                xs + 0.24 * (j - 1),
                [r[key] for r in data],
                0.24,
                color=color,
                label=tag,
            )
            b.set_title(title)
        ax[2].bar(
            xs + 0.24 * (j - 1),
            [r["slow_only"] - r["mse"] for r in data],
            0.24,
            color=color,
        )
    ax[2].axhline(0, color="#333333", lw=1)
    ax[2].set_title("MSE increase if flow is removed")
    for b in ax:
        b.set(xticks=xs, xticklabels=[f"Pump {p}" for p in PUMPS])
        b.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(iq.OUT / "separated_echo.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
