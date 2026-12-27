"""Conditional joint draws of two velocity proxies and 27 spectral powers."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import logsumexp
import matplotlib.pyplot as plt
from water_vectors import maps, vector, feat, filtered, estimate
from spectrum_flow import transform, spectrum, target, OUT


class Mixture(nn.Module):
    """Shared mixture index couples velocity and spectral log ratios."""

    def __init__(self, dim, k=4):
        super().__init__()
        self.k = k
        self.network = nn.Sequential(
            nn.Linear(dim, 48), nn.SiLU(), nn.Linear(48, k * 57)
        )

    def forward(self, x):
        a = self.network(x).view(len(x), self.k, 57)
        return (
            a[:, :, 0].log_softmax(1),
            a[:, :, 1:29],
            1.6 * (a[:, :, 29:] / 1.6).tanh(),
        )


def density(y, m, s):
    return -0.5 * ((y[:, None] - m) * (-s).exp()).square() - s - 0.5 * np.log(2 * np.pi)


def design(b, iq, G):
    left = np.arange(len(b)) % 25 < 11
    right = np.arange(len(b)) % 25 >= 14

    def packet(ix, start):
        y = b[ix, :, start : start + 32]
        q = iq[ix, start : start + 32]
        x = feat(y[:, :, :4])
        v = vector(filtered(y[:, :, 4:]), G)
        p = target(q)
        return x, np.column_stack((v, transform(p)))

    support = [packet(left, t) for t in [0, 32]]
    return tuple(map(np.vstack, zip(*support))), packet(right, 64)


def fit(train, seed):
    torch.manual_seed(seed)
    x, y = train
    u = x.mean(0), x.std(0).clip(min=1e-6)
    v = y.mean(0), y.std(0).clip(min=1e-6)
    x, y = torch.Tensor((x - u[0]) / u[1]), torch.Tensor((y - v[0]) / v[1])
    net = Mixture(x.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(32):
        for j in torch.randperm(len(x)).split(110):
            w, m, s = net(x[j])
            loss = -torch.logsumexp(w + density(y[j], m, s).sum(-1), 1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return net.eval(), u, v


@torch.no_grad()
def predict(model, x):
    net, u, v = model
    w, m, s = net(torch.Tensor((x - u[0]) / u[1]))
    return w.double().numpy(), m.numpy() * v[1] + v[0], s.numpy() + np.log(v[1])


def draw(params, seed, n=256):
    w, m, s = params
    rng = np.random.default_rng(seed)
    j = (
        (rng.random((len(w), n, 1)) > np.exp(w).cumsum(1)[:, None, :])
        .sum(-1)
        .clip(max=w.shape[1] - 1)
    )
    rows = np.arange(len(w))[:, None]
    return m[rows, j] + np.exp(s[rows, j]) * rng.normal(size=(len(w), n, 28))


def log_scores(params, y):
    w, m, s = params
    logp = -0.5 * ((y[:, None] - m) * np.exp(-s)) ** 2 - s - 0.5 * np.log(2 * np.pi)
    lv, lp = logp[:, :, :2].sum(2), logp[:, :, 2:].sum(2)
    joint = logsumexp(w + lv + lp, axis=1)
    independent = logsumexp(w + lv, axis=1) + logsumexp(w + lp, axis=1)
    return joint, independent


def crps(x, y):
    n = x.shape[1]
    penalty = (np.sort(x, axis=1) * (2 * np.arange(n) + 1 - n)).sum(1) / n**2
    return float((np.abs(x - y[:, None]).mean(1) - penalty).mean())


def rmse(pred, ref):
    e = np.mean((pred - ref) ** 2, 0)
    return dict(vector=np.sqrt(e.sum()), x=np.sqrt(e[0]), z=np.sqrt(e[1]))


def blend(gain, alpha):
    if alpha == 0:
        return np.zeros_like(gain)
    if alpha == 1:
        return gain
    return np.logaddexp(np.log1p(-alpha), np.log(alpha) + gain)


def calibrate(train, seed):
    # Hold out each 32-frame block on the support grid in turn.
    x, y = train
    parts = []
    for a, b in [(slice(0, 275), slice(275, None)), (slice(275, None), slice(0, 275))]:
        net = fit((x[a], y[a]), seed)
        joint, prod = log_scores(predict(net, x[b]), y[b])
        parts.append(joint - prod)
    grid = np.linspace(0, 1, 101)
    return grid[np.argmax([blend(np.concatenate(parts), a).mean() for a in grid])]


def score(params, y, reference, mask, seed, alpha):
    joint, ind = log_scores(params, y)
    samp = draw(params, seed)
    w, m, s = params
    mean = (np.exp(w[:, :, None]) * m).sum(1)[:, :2]
    p = spectrum(samp[:, :, 2:])
    true = spectrum(y[:, 2:])
    mass = p[:, :, :13].sum(-1)
    truth = true[:, :13].sum(-1)
    lo, hi = np.quantile(samp[:, :, :2], [0.05, 0.95], axis=1)

    def cov(a, b, c):
        return ((a <= b) & (b <= c)).mean(0).tolist()

    return dict(
        joint_nll=-joint.mean(),
        alpha=alpha,
        calibrated_gain=blend(joint - ind, alpha).mean(),
        product_nll=-ind.mean(),
        gain_nats=(joint - ind).mean(),
        spectrum_crps=crps(mass, truth),
        spectral_l1=np.abs(p.mean(1) - true).sum(1).mean(),
        mass90=cov(np.quantile(mass, 0.05, 1), truth, np.quantile(mass, 0.95, 1)),
        proxy=rmse(mean, y[:, :2]),
        proxy90=cov(lo, y[:, :2], hi),
        map42=rmse(mean[mask], reference[mask]),
        map275=rmse(mean, reference),
        map42_90=cov(lo[mask], reference[mask], hi[mask]),
        map42_width=(hi - lo)[mask].mean(0).tolist(),
    )


def average(runs):
    if isinstance(runs[0], dict):
        return {k: average([x[k] for x in runs]) for k in runs[0]}
    return np.mean(runs, 0).tolist()


def main(folder):
    data, control, ref = {}, {}, {}
    for k in ("Acq0", "Acq1"):
        a = np.load(folder / (k + "beams.npz"))
        data[k] = design(a["y"], np.load(folder / (k + ".npy")), a["matrix"])
        v, p = maps(folder, k)
        right = np.arange(len(p[1])) % 25 >= 14
        mask = p[1, right] >= np.quantile(p[1, right], 0.85)
        ref[k] = v[1, right], mask
        control[k] = {
            tag: rmse(z[right][mask], v[1, right][mask])
            for tag, z in estimate(a["y"], a["matrix"]).items()
        }
    results = {}
    for source, (train, _) in data.items():
        for seed in (801, 802, 803, 804, 805):
            alpha = calibrate(train, seed)
            net = fit(train, seed)
            for k, (_, test) in data.items():
                kind = "Local" if k == source else "Transfer"
                res = score(predict(net, test[0]), test[1], *ref[k], seed, alpha)
                results.setdefault(k, {}).setdefault(kind, []).append(res)
    means = {
        k: {tag: average(vals) for tag, vals in r.items()} for k, r in results.items()
    }
    print(json.dumps(means, indent=1))
    (OUT / "joint_waterloo.json").write_text(
        json.dumps(
            dict(means=means, controls=control, runs=results), indent=2, allow_nan=False
        )
        + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.7), layout="constrained")
    cols = ["#344e75", "#da873b", "#008572", "#965991"]
    for a, key, title in zip(
        ax[:2],
        ["gain_nats", "spectrum_crps"],
        ["A   Gain in nats (× calibrated)", "B   Positive power CRPS"],
    ):
        for i, tag in enumerate(("Transfer", "Local")):
            for j, k in enumerate(data):
                vals = [r[key] for r in results[k][tag]]
                x = j + 0.23 * (i - 0.5)
                a.scatter(
                    x + np.linspace(-0.035, 0.035, len(vals)),
                    vals,
                    color=cols[1 + i],
                    s=16,
                    alpha=0.65,
                )
                if key == "gain_nats":
                    a.scatter(
                        x,
                        np.mean([r["calibrated_gain"] for r in results[k][tag]]),
                        color=cols[i + 1],
                        marker="X",
                        edgecolor="k",
                        lw=0.5,
                        s=58,
                        zorder=5,
                    )
                a.hlines(
                    np.mean(vals),
                    x - 0.085,
                    x + 0.085,
                    color=cols[1 + i],
                    lw=2.5,
                    label=tag if j == 0 else None,
                )
        a.set_title(title, fontsize=11)
        a.set_xlim(-0.45, 1.45)
    ax[0].axhline(0, color=".4", ls=":")
    ax[1].set_ylim(top=0.085)
    ax[1].legend(frameon=False, fontsize=8)
    for i, tag in enumerate(("Short", "Transfer", "Local", "Ridge")):
        vals = [
            (
                control[k]["Local" if tag == "Ridge" else "Short"]
                if tag in ("Short", "Ridge")
                else means[k][tag]["map42"]
            )["vector"]
            for k in data
        ]
        ax[2].bar(np.arange(2) + 0.19 * (i - 1.5), vals, 0.18, label=tag, color=cols[i])
    ax[2].legend(frameon=False, fontsize=8, ncol=2)
    ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.25)
    ax[2].set_title("C   Vector map RMSE (m/s)", fontsize=11)
    for a in ax:
        a.set_xticks(range(2), list(data))
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "joint_waterloo.png", dpi=170)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
