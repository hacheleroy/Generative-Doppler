"""Supervised complex mixture separator on controlled signals in measured backgrounds."""

import sys, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from latent_flow import read, fit, condition, complex_noise, auc, OUT

TUBES = ["4 mm", "2 mm"]
LEVELS = [-30, -20, -10, 0]


def inject(t, rng, db=None, chirp=False):
    n = len(t)
    w = rng.uniform(-0.9, 0.9, n) * np.pi
    r = rng.uniform(0.82, 0.97, n)
    b = complex_noise(rng, t.shape)
    slope = rng.uniform(-1, 1, n) if chirp else np.zeros(n)
    for j in range(1, t.shape[1]):
        a = r * np.exp(1j * (w + (j - 2) * slope))
        b[:, j] = a * b[:, j - 1] + np.sqrt(1 - r * r) * b[:, j]
    if db is None:
        power = 10 ** rng.uniform(-3, 0, n) * (rng.random(n) > 0.2)
    else:
        power = 10.0 ** (db / 10)
    return b * np.sqrt(power * np.mean(abs(t) ** 2, 1))[:, None]


def encode(x):
    rms = np.sqrt(np.mean(abs(x) ** 2, axis=1, keepdims=True)).clip(1e-20)
    phase = np.angle(np.take_along_axis(x, abs(x).argmax(1)[:, None], 1))
    scale = rms * np.exp(1j * phase)
    u = x / scale
    base = u - u.mean(1, keepdims=True)
    features = np.c_[u.real, u.imag, np.log(np.mean(abs(base) ** 2, 1) + 1e-9)]
    return torch.Tensor(features), scale, base


def params(net, f):
    z = net(f).view(-1, 4, 13)
    return (
        z[:, :, 0].log_softmax(1),
        torch.complex(z[:, :, 1:5], z[:, :, 5:9]),
        z[:, :, 9:].clamp(-14, 2),
    )


def learn(bg, seed, steps=1400):
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = nn.Sequential(
        nn.Linear(9, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 52)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for j in range(steps):
        t = bg[g.integers(len(bg), size=256), :4]
        b = inject(t, g)
        f, s, d = encode(t + b)
        target = torch.as_tensor(b / s - d, dtype=torch.cfloat)
        logp, mu, lv = params(net, f)
        loglik = logp - (lv + abs(mu - target[:, None]).square() * (-lv).exp()).sum(2)
        loss = -loglik.logsumexp(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def separate(net, x, rng, count=0):
    f, s, d = encode(x)
    lp, mu, lv = params(net, f)
    p = lp.exp().numpy().astype(float)
    p /= p.sum(1, keepdims=True)
    means = (mu.numpy() + d[:, None]) * s[:, None]
    mean = (means * p[:, :, None]).sum(1)
    if not count:
        return mean, None
    k = (rng.random((len(x), count, 1)) > p.cumsum(1)[:, None]).sum(2).clip(max=3)
    ix = (np.arange(len(x))[:, None], k)
    b = (
        means[ix]
        + complex_noise(rng, (*k.shape, 4)) * np.exp(0.5 * lv.numpy()[ix]) * s[:, None]
    )
    return mean, (x[:, None] - b, b)


def power(x):
    return np.mean(abs(x) ** 2, 1)


def evaluate(net, t, bolus, old, g):
    draw = np.random.default_rng(3584)
    rows = []
    for chirp in [False, True]:
        for db in LEVELS:
            b = inject(t, g, db, chirp)[:, :4]
            x = t[:, :4] + b
            mean, (bg, flow) = separate(net, x, draw, 128)
            assert np.allclose(bg + flow, x[:, None])
            old_b = condition(x, old)[-1][:, :4]

            def nmse(z):
                return power(z - b).sum() / power(b).sum()

            lo, hi = np.quantile(flow.real, [0.05, 0.95], axis=1)
            rows.append(
                dict(
                    db=db,
                    chirp=chirp,
                    learned=nmse(mean),
                    previous=nmse(old_b),
                    demean=nmse(x - x.mean(1, keepdims=True)),
                    real_coverage=((lo <= b.real) & (b.real <= hi)).mean(),
                )
            )
    scores = []
    phase = []
    for y in [t, bolus]:
        x = y[:, :4]
        est = separate(net, x, draw)[0]
        dc = x - x.mean(1, keepdims=True)
        scores.append([power(z) / power(x) for z in [est, dc]])

        def angle(z):
            return np.angle((z[:, 1:] * z[:, :-1].conj()).sum(1))

        tail = y[:, 4:]
        ref = angle(tail - tail.mean(1, keepdims=True))
        phase.append([np.mean(1 - np.cos(angle(z) - ref)) for z in [est, dc]])
    real = {}
    for i, k in enumerate(["learned", "demean"]):
        a, b = [r[i] for r in scores]
        real[k] = dict(
            auc=auc(b, a),
            baseline_median=np.median(a),
            bolus_median=np.median(b),
            phase_loss=phase[1][i],
            n_base=len(a),
            n_bolus=len(b),
        )
    return dict(controlled=rows, real=real)


def main(cache):
    train, test = read(cache)
    old = fit(train)
    out = {}
    for j, name in enumerate(["pooled"] + TUBES):
        bg = np.concatenate(train[:2]) if j == 0 else train[j - 1]
        net = learn(bg, 834 + j)
        out[name] = {}
        g = np.random.default_rng(492)
        for k in TUBES:
            # Always advance the same injection stream, including the omitted tube.
            row = evaluate(net, test[k + " baseline"], test[k + " bolus"], old, g)
            if name != k:
                out[name][k] = row
                print(name, k, row, flush=True)
    (OUT / "injected_flow.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#06796f", "#385575", "#c07336"]
    for i, k in enumerate(TUBES):
        rows = out["pooled"][k]["controlled"]
        for c, key, label in zip(
            colors,
            ["learned", "demean", "previous"],
            ["Supervised", "Demean", "Previous joint"],
        ):
            ax[i].plot(LEVELS, [r[key] for r in rows[:4]], "o-", color=c, label=label)
        ax[i].axhline(1, lw=0.8, color="0.5")
        ax[i].set(
            yscale="log", xlabel="Added power (dB)", ylabel="Flow NMSE", xticks=LEVELS
        )
    ax[0].legend(frameon=False, fontsize=8)
    for i, (tag, label) in enumerate(
        [("pooled", "Supervised"), ("demean", "Variance"), ("transfer", "Other tube")]
    ):
        a = [
            out[TUBES[1 - j] if tag == "transfer" else "pooled"][k]["real"][
                "demean" if tag == "demean" else "learned"
            ]["auc"]
            for j, k in enumerate(TUBES)
        ]
        ax[2].bar(np.arange(2) + 0.24 * (i - 1), a, 0.23, color=colors[i], label=label)
    ax[2].set(
        ylim=(0.5, 1.02),
        ylabel="Bolus vs. baseline AUC",
        xticks=[0, 1],
        xticklabels=TUBES,
    )
    ax[2].legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        columnspacing=0.8,
        handlelength=1.1,
    )
    for a, title in zip(
        ax, ["A   Injections, 4 mm", "B   Injections, 2 mm", "C   Measured clips"]
    ):
        a.spines[["top", "right"]].set_visible(False)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    fig.savefig(OUT / "injected_flow.png", dpi=165)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
