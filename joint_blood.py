"""Joint conditional density of axial tissue motion and four complex blood echoes."""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from advected import (
    A,
    B,
    NY,
    PRF,
    TIMES,
    Z0,
    focus,
    packet,
    cloud,
    speed,
    patches,
    velocity,
    OUT,
)


def scenes(train, shift=False):
    factor = 0.7 if shift else 1.0
    z, x = np.mgrid[-25:26, -25:26] * 0.00012
    s = A * x + B * z
    r = A * z - B * x
    das = focus(x.ravel(), Z0 + z.ravel())
    for seed in range(20 if train else 8):
        for radius in ([0.0015] if shift else [0.001, 0.002]):
            g = np.random.default_rng(
                (84000 if train else (16000 if shift else 6250))
                + seed
                + int(radius * (100000 if train else 10000))
            )
            blood = cloud(g, radius, False)
            tissue = cloud(g, radius, True)
            mask = (abs(s) <= 0.0015) & (
                abs(r) < radius - (0.045 if shift else 0.03) * max(abs(TIMES))
            )
            edge = radius - abs(r[mask]) < 0.00035
            noise = (
                g.standard_normal(x.shape + (4,))
                + 1j * g.standard_normal(x.shape + (4,))
            ) / np.sqrt(2)
            walls = (
                [0.0, -g.uniform(0.004, 0.035), g.uniform(0.004, 0.035)]
                if train
                else [0.0, -0.03, 0.03]
            )
            if shift:
                walls = [-0.045, 0.045]
            for wall in walls:
                clutter = packet(tissue, 0, wall, das).reshape(noise.shape)
                for rev in [False, True]:
                    v = factor * speed(blood[1], radius, rev)
                    flow = packet(blood, v, wall, das).reshape(noise.shape)
                    truth = factor * B * speed(r[mask], radius, rev) + A * wall
                    mix = (
                        flow
                        + clutter
                        + noise * np.sqrt(np.mean(abs(flow[mask]) ** 2) * 0.001)
                    )
                    yield patches(mix, mask), flow[mask], truth, edge, dict(
                        seed=seed,
                        diameter_mm=radius * 2000,
                        wall=float(wall),
                        reverse=rev,
                    )


def encode(x, blood, wall):
    # Rotate into a data-defined frame. No mask, coordinates or true speeds in inputs.
    lag = (x[:, :, 1:] * x[:, :, :-1].conj()).sum((1, 2))
    angle = np.angle(lag)
    ph = np.exp(-1j * angle[:, None] * PRF * TIMES)
    u = x * ph[:, None]
    phase = np.exp(-1j * np.angle(u[:, 4].mean(1)))
    u = u * phase[:, None, None]
    ref = ph * phase[:, None]
    delta = u - u.mean(2, keepdims=True)
    fx = np.c_[
        np.arcsinh(u.reshape(len(x), -1).real / 4),
        np.arcsinh(u.reshape(len(x), -1).imag / 4),
        np.arcsinh(delta.reshape(len(x), -1).real),
        np.arcsinh(delta.reshape(len(x), -1).imag),
        angle / 0.3,
    ]
    b = blood * ref / 2.0
    motion = angle * NY / np.pi
    y = np.c_[(wall * A - motion) / 0.03, b.real, b.imag]
    return torch.Tensor(fx), torch.Tensor(y), ref, motion


def params(raw):
    a = raw.view(-1, 4, 28)
    mu, logsd, f = a[:, :, 1:].chunk(3, -1)
    return a[:, :, 0].log_softmax(-1), mu, (2 * logsd).clamp(-8, 6).exp(), f


def logprob(p, y, start=0):
    # Component covariance diag(v) + f f^T. Integrate the shared latent analytically.
    w, mu, v, f = p
    d = (y[:, None] - mu)[:, :, start:]
    v, f = v[:, :, start:], f[:, :, start:]
    s = 1 + (f.square() / v).sum(-1)
    q = (d.square() / v).sum(-1) - (f * d / v).sum(-1).square() / s
    ll = -0.5 * (q + s.log() + v.log().sum(-1) + d.size(-1) * np.log(2 * np.pi))
    return (w + ll).logsumexp(1)


def draw(p, n, g):
    w, mu, v, f = p
    j = torch.multinomial(w.exp(), n, replacement=True, generator=g)
    i = torch.arange(len(w))[:, None]
    return (
        mu[i, j]
        + v[i, j].sqrt() * torch.randn(len(w), n, 9, generator=g)
        + f[i, j] * torch.randn(len(w), n, 1, generator=g)
    )


def fit(x, y, start):
    torch.manual_seed(771)
    net = nn.Sequential(
        nn.Linear(x.size(-1), 128),
        nn.SiLU(),
        nn.Linear(128, 96),
        nn.SiLU(),
        nn.Linear(96, 112),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for it in range(3200):
        if it == 2500:
            opt.param_groups[0]["lr"] = 0.0005
        i = torch.randint(len(x), (384,))
        loss = -logprob(params(net(x[i])), y[i], start).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(nets, shift=False):
    rows = []
    for x, b, truth, edge, info in scenes(False, shift):
        fx, y, ref, base = encode(x, b, info["wall"])
        vals = {}
        for tag, net in nets.items():
            p = params(net(fx))
            w, mu, v, f = p
            mean = (w.exp()[..., None] * mu).sum(1).numpy()
            pred = 2 * (mean[:, 1:5] + 1j * mean[:, 5:]) / ref
            pit = (
                w.exp()[..., None]
                * torch.special.ndtr((y[:, None] - mu) / (v + f.square()).sqrt())
            ).sum(1)
            covered = ((pit >= 0.05) & (pit <= 0.95)).numpy()
            vals[tag] = dict(
                nll=-logprob(p, y, 1).numpy(),
                coverage=covered[:, 1:].mean(-1),
                err=np.mean(abs(pred - b) ** 2, 1),
                v2=(velocity(pred, NY) - truth) ** 2,
            )
            if tag == "Joint":
                vals[tag].update(
                    wall2=(base + mean[:, 0] * 0.03 - A * info["wall"]) ** 2,
                    wall_coverage=covered[:, 0],
                    lag2=(base - A * info["wall"]) ** 2,
                )
        for reg, ix in [("Edge", edge), ("Core", ~edge)]:
            row = dict(**info, region=reg)
            for tag, a in vals.items():
                m = {k: float(u[ix].mean()) for k, u in a.items()}
                m["nmse"] = float(m.pop("err") / np.mean(abs(b[ix]) ** 2))
                for k in ["wall", "lag", "v"]:
                    if k + "2" in m:
                        m[k + "_rmse"] = float(np.sqrt(m.pop(k + "2")))
                row[tag] = m
            rows.append(row)
    return rows


def save(rows, shift):
    prev = json.loads((OUT / "advected.json").read_text())
    summary = {}
    for reg in ["Edge", "Core"]:
        for moving in [False, True]:
            tag = reg + (" moving" if moving else " fixed")
            q = [r for r in rows if r["region"] == reg and bool(r["wall"]) == moving]
            summary[tag] = {
                name: {k: np.mean([r[name][k] for r in q]) for k in q[0][name]}
                for name in ["Blood", "Joint"]
            }
            old = prev["summary"][tag]
            summary[tag]["Patch"] = dict(
                nmse=old["nmse"]["Patch"], v_rmse=old["rmse"]["Patch"]
            )
            summary[tag]["Pool"] = dict(v_rmse=old["rmse"]["Pool"])
    (OUT / "joint_blood.json").write_text(
        json.dumps(
            dict(summary=summary, rows=rows, shift=shift), indent=1, allow_nan=False
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#9a5832", "#416388", "#008375"]
    for a, key in zip(ax[:2], ["nmse", "v_rmse"]):
        for i, k in enumerate(["Patch", "Blood", "Joint"]):
            a.bar(
                np.arange(4) + 0.25 * (i - 1),
                [u[k][key] for u in summary.values()],
                0.23,
                label=k,
                color=colors[i],
            )
    ax[0].set(yscale="log", ylabel="Complex NMSE")
    ax[0].axhline(1, ls=":", color="gray")
    ax[1].set(ylabel="Velocity RMSE (m/s)")
    for i, k in enumerate(["wall_coverage", "coverage"]):
        ax[2].bar(
            np.arange(4) + 0.32 * (i - 0.5),
            [100 * u["Joint"][k] for u in summary.values()],
            0.3,
            color=["#904888", "#008375"][i],
            label=["Tissue", "IQ"][i],
        )
    ax[2].set(ylabel="Marginal coverage (%)", ylim=(0, 109))
    ax[2].axhline(90, ls=":", color="gray")
    for a, title in zip(
        ax,
        [
            "A   Blood separation",
            "B   Axial blood velocity",
            "C   Joint model, 90% intervals",
        ],
    ):
        a.set(xticks=range(4), xticklabels=[k.replace(" ", "\n") for k in summary])
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.tick_params(labelsize=9)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax[1:]:
        a.legend(
            frameon=False,
            ncol=3,
            fontsize=8,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
        )
    fig.savefig(OUT / "joint_blood.png", dpi=165)


def run():
    data = [encode(x, b, i["wall"])[:2] for x, b, _, _, i in scenes(True)]
    x, y = [torch.cat(z) for z in zip(*data)]
    print(len(y), flush=True)
    nets = {k: fit(x, y, j) for k, j in [("Blood", 1), ("Joint", 0)]}
    print("fitted", flush=True)
    save(evaluate(nets), evaluate(nets, True))


if __name__ == "__main__":
    run()
