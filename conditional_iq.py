"""Optically conditioned IQ simulation and transfer to different Twente files."""

from pathlib import Path
import sys, json
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
import iq_sbi as iq

PUMPS = [80, 120, 160]
MODES = ["Base", "Global", "Conditional", "Shuffled"]


def load(root, p, start):
    from registered_flow import positions, RADIUS

    xy = positions()
    angles = torch.Tensor(np.arctan2(xy[:, 0], xy[:, 1] + 1000 * RADIUS))
    d = np.load(root / f"ensemble{p}_{start}.npz")
    u = torch.tensor(d["u"], dtype=torch.cfloat)
    u = torch.stack(u.split(4, dim=-1))
    count = d["ok"].sum(1)
    v = (d["vel"] * d["ok"][..., None]).sum(1) / count.clip(1)[..., None]
    mask = count > 0
    return u[mask], torch.Tensor(v[mask]), angles.expand(16, 49)[mask]


def covariance(u):
    # Stacked two-view, four-pulse sample covariance over nine sites.
    a = u.flatten(2)
    a = a / (a.abs().square().mean((1, 2), keepdim=True) + 1.0e-15).sqrt()
    return torch.view_as_real(a.mH @ a / 9).flatten(1)


class Scales(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.net = nn.Sequential(nn.Linear(4, 12), nn.Tanh(), nn.Linear(12, 5))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, v):
        x = v / 80
        x = torch.cat([x, x.abs()], 1)
        if self.mode == "Base":
            return torch.ones_like(v[:, :1]).expand(-1, 5)
        if self.mode == "Global":
            x = torch.zeros_like(x)
        return torch.exp(1.6 * self.net(x).tanh())


def synth(net, v, theta):
    n = len(v)
    params = torch.cat(
        [iq.instrument(n, "fixed")[:, :4], iq.instrument(n, "random")[:, 4:] * net(v)],
        1,
    )
    return iq.simulate(v, 9 * torch.randn(n, 2, 2), params, theta, iq.random_inputs(n))


def energy(a, b, target):
    dist = lambda x, y: torch.linalg.vector_norm(x - y, dim=1) / np.sqrt(x.size(1))
    return 0.5 * (dist(a, target) + dist(b, target) - dist(a, b))


def calibrate(data, mode):
    torch.manual_seed(560)
    net = Scales(mode)
    history = []
    if mode == "Base":
        return net, history
    u, v, theta = data
    z = covariance(u)
    if mode == "Shuffled":
        v = v[torch.randperm(len(v))]
    opt = torch.optim.Adam(net.parameters(), lr=0.025)
    for _ in range(160):
        i = torch.randint(len(v), (128,))
        y, t = v[i], theta[i]
        a, b = covariance(synth(net, y, t)), covariance(synth(net, y, t))
        loss = energy(a, b, z[i]).mean() + 0.0005 * net(y).log().square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        history.append(loss.item())
    return net.eval(), history


def invert(net, v, theta, seed):
    torch.manual_seed(seed)
    X, Y = [], []
    with torch.no_grad():
        for _ in range(32):
            idx = torch.randint(len(v), (256,))
            y, t = v[idx], theta[idx]
            u = synth(net, y, t)
            X.append(iq.features(u, iq.matrix(iq.instrument(len(y), "fixed"), t)))
            Y.append(y)
    x, y = torch.cat(X), torch.cat(Y)
    return fit_inverse(x, y)


def fit_inverse(x, y):
    inv = iq.Posterior(x)
    opt = torch.optim.AdamW(inv.parameters(), lr=0.003)
    for _ in range(16):
        for i in torch.randperm(len(x)).split(512):
            loss = -iq.logprob(*inv(x[i]), y[i]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return inv.eval()


@torch.no_grad()
def fidelity(net, u, v, t):
    # Optical velocities enter this forward diagnostic only at evaluation.
    torch.manual_seed(561)
    scores = []
    for a, b, c in zip(u.split(128), v.split(128), t.split(128)):
        z = covariance(a)
        scores.extend(
            [
                energy(covariance(synth(net, b, c)), covariance(synth(net, b, c)), z)
                for _ in range(6)
            ]
        )
    return float(torch.cat(scores).mean())


def test_features(u, t):
    return iq.features(u, iq.matrix(iq.instrument(len(t), "fixed"), t))


def controls(root, out):
    # Fit directly to source observations using equal resampled training counts.
    u, v, t = tuple(torch.cat(xs) for xs in zip(*[load(root, p, 448) for p in PUMPS]))
    x = test_features(u, t)
    for name in ["Direct", "Angle"]:
        models = []
        for seed in iq.SEEDS:
            torch.manual_seed(seed)
            ids = torch.randint(len(v), (8192,))
            a = x if name == "Direct" else x[:, -4:]
            models.append(fit_inverse(a[ids], v[ids]))
        for row in out["rows"]:
            u, y, ang = load(root, row["pump"], 0)
            a = test_features(u, ang)
            if name == "Angle":
                a = a[:, -4:]
            row["methods"][name] = dict(scores=[iq.score(net, a, y) for net in models])


def run(root):
    torch.set_num_threads(1)
    train = tuple(torch.cat(xs) for xs in zip(*[load(root, p, 448) for p in PUMPS]))
    _, v, t = train
    fit = {mode: calibrate(train, mode) for mode in MODES}
    nets = {
        mode: [invert(net, v, t, s) for s in iq.SEEDS] for mode, (net, _) in fit.items()
    }
    out = dict(
        n=len(v),
        prior=v.mean(0).tolist(),
        loss={k: h for k, (_, h) in fit.items()},
        scales={
            k: {i: u.tolist() for i, u in net.state_dict().items()}
            for k, (net, _) in fit.items()
        },
        rows=[],
    )
    for p in PUMPS:
        u, y, angle = load(root, p, 0)
        x = test_features(u, angle)
        row = dict(
            pump=p,
            n=len(y),
            prior=float((y - v.mean(0)).square().sum(1).mean().sqrt()),
            methods={},
        )
        for mode, (net, _) in fit.items():
            r = dict(
                energy=fidelity(net, u, y, angle),
                scores=[iq.score(inv, x, y) for inv in nets[mode]],
            )
            row["methods"][mode] = r
            print(
                p,
                mode,
                r["energy"],
                np.mean([s["rmse"] for s in r["scores"]]),
                flush=True,
            )
        out["rows"].append(row)
    controls(root, out)
    (iq.OUT / "conditional_iq.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for j, (mode, color) in enumerate(
        zip(
            MODES + ["Direct", "Angle"],
            ["#7a899d", "#4365a0", "#007968", "#bb8033", "#6c3e78", "#cf6047"],
        )
    ):
        for i, key in enumerate(["energy", "rmse", "coverage"]):
            if i == 0 and mode not in MODES:
                continue
            rows = [r["methods"][mode] for r in out["rows"]]
            a = np.array(
                [[r[key]] if not i else [s[key] for s in r["scores"]] for r in rows]
            )
            ax[i].bar(
                np.arange(3) + (0.20 * (j - 1.5) if not i else 0.14 * (j - 2.5)),
                a.mean(1),
                0.19 if not i else 0.135,
                color=color,
                label=mode,
                yerr=a.std(1),
            )
    ax[1].hlines(
        [r["prior"] for r in out["rows"]],
        np.arange(3) - 0.43,
        np.arange(3) + 0.43,
        label="Training mean",
        lw=2,
        color="#a52e43",
    )
    ax[2].axhline(0.8, color=".3", ls="--", lw=1)
    ax[2].set_ylim(0, 1.05)
    for a, title in zip(
        ax, ["IQ covariance energy score", "Vector RMSE (mm/s)", "Marginal coverage"]
    ):
        a.set(
            xticks=range(3),
            xticklabels=PUMPS,
            xlabel="Pump (V) at 3.4 V transmit",
            title=title,
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=7,
        frameon=False,
    )
    fig.savefig(iq.OUT / "conditional_iq.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
