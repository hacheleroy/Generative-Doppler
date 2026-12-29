"""Fit nuisance distributions to unlabelled Twente IQ before four-pulse SBI."""

import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import iq_sbi as iq

PUMPS = [80, 120, 160]


def moments(u):
    # Dimensionless statistics, independent of global complex gain.
    x = iq.features(u, torch.zeros(len(u), 2, 2))[:, :36]
    power = lambda v: v.abs().square().mean((1, 2, 3))
    dynamic = power(u - u.mean(-1, keepdim=True)) / power(u).clamp_min(1.0e-14)
    x = torch.cat([x, dynamic[:, None]], 1)
    return torch.cat([x.mean(0), x.std(0, unbiased=False)])


def acquire(root, p):
    u = torch.tensor(np.load(root / f"ensemble{p}_448.npz")["u"], dtype=torch.cfloat)
    return moments(torch.cat(u.split(4, dim=-1), dim=0))


def target(stats, held):
    return torch.stack([stats[k] for k in PUMPS if k != held]).mean(0)


def scale(z):
    return (1.6 * z.tanh()).exp()


def simulate(n, z, angles):
    v = (2 * torch.rand(n, 2) - 1) * torch.tensor([165.0, 85.0])
    shear = torch.randn(n, 2, 2) * 9
    theta = angles[torch.randint(len(angles), (n,))]
    p = torch.cat(
        [
            iq.instrument(n, "fixed")[:, :4],
            iq.instrument(n, "random")[:, 4:] * scale(z),
        ],
        1,
    )
    return iq.simulate(v, shear, p, theta, iq.random_inputs(n)), iq.matrix(p, theta), v


def calibrate(goal, angles):
    torch.manual_seed(5533)
    z = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.045)
    curve = []
    for j in range(120):
        u, _, _ = simulate(192, z, angles)
        diff = (moments(u) - goal).square().mean()
        loss = diff + 0.0001 * z.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(diff.item())
    return z.detach(), curve


def fit(z, angles, seed):
    torch.manual_seed(seed)
    X, Y = [], []
    for _ in range(64):
        u, F, v = simulate(256, z, angles)
        X.append(iq.features(u, F))
        Y.append(v)
    x, y = torch.cat(X), torch.cat(Y)
    net = iq.Posterior(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(24):
        for i in torch.randperm(len(x)).split(512):
            loss = -iq.logprob(*net(x[i]), y[i]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def discrepancy(z, angles, test):
    torch.manual_seed(5507)
    a = moments(torch.cat([simulate(256, z, angles)[0] for _ in range(16)]))
    return float((a - test).square().mean().sqrt())


def run(root):
    from registered_flow import positions, RADIUS

    torch.set_num_threads(1)
    xy = positions()
    angles = torch.Tensor(np.arctan2(xy[:, 0], xy[:, 1] + 1000 * RADIUS))
    stats = {p: acquire(root, p) for p in PUMPS}
    out = []
    base = torch.zeros(5)
    params = []
    for p in PUMPS:
        z, curve = calibrate(target(stats, p), angles)
        params.append(z)
        out.append(
            dict(
                pump=p,
                factors=scale(z).tolist(),
                loss=curve,
                before=discrepancy(base, angles, stats[p]),
                after=discrepancy(z, angles, stats[p]),
                scores=[],
            )
        )
        print(p, scale(z), out[-1]["before"], out[-1]["after"], flush=True)
    for seed in iq.SEEDS:
        fixed = fit(base, angles, seed)
        for r, z in zip(out, params):
            net = fit(z, angles, seed)
            x, y = iq.twente(root, r["pump"])
            scores = dict(
                seed=seed, control=iq.score(fixed, x, y), calibrated=iq.score(net, x, y)
            )
            r["scores"].append(scores)
            print(r["pump"], scores, flush=True)
    (iq.OUT / "calibrated_iq.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for j, (tag, color) in enumerate(
        zip(["control", "calibrated"], ["#47659b", "#007a68"])
    ):
        for i, key in enumerate(["moments", "rmse", "coverage"]):
            if i == 0:
                vals = np.array([[r[["before", "after"][j]]] for r in out])
            else:
                vals = np.array([[s[tag][key] for s in r["scores"]] for r in out])
            ax[i].bar(
                np.arange(3) + 0.36 * (j - 0.5),
                vals.mean(1),
                0.35,
                color=color,
                label=tag.capitalize(),
                yerr=vals.std(1),
            )
    ax[1].hlines(
        [r["scores"][0]["control"]["zero"] for r in out],
        np.arange(3) - 0.39,
        np.arange(3) + 0.39,
        label="Zero velocity",
        color="#bf5715",
        lw=2,
    )
    ax[2].axhline(0.8, ls="--", lw=1, color=".2")
    ax[2].set_ylim(0, 1.05)
    for a, title in zip(
        ax, ["IQ moment discrepancy", "Vector RMSE (mm/s)", "Marginal coverage"]
    ):
        a.set(
            xticks=range(3), xticklabels=PUMPS, xlabel="Excluded pump (V)", title=title
        )
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    fig.savefig(iq.OUT / "calibrated_iq.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
