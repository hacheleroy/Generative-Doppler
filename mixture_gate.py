"""Continuous mixture weights from four echoes, including a frozen probe transfer."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.linalg import helmert
from scipy.special import expit
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from regional import block, utility, gain, stack, design, OUT, top
from water_vectors import lag, filtered

# Mixture of an independent model and a fixed, moderately coupled model.
ALPHA = 0.5


def mixture(log_ratio, logit):
    return np.logaddexp(0, logit + log_ratio) - np.logaddexp(0, logit)


def fit_gate(x, ratio):
    # Ridge penalty on slopes only. Bounded coefficients avoid an infinite intercept.
    def loss(w):
        h = x @ w
        grad = x.T @ (expit(h) - expit(h + ratio))
        grad[1:] += 4 * w[1:]
        return -mixture(ratio, h).sum() + 2 * w[1:] @ w[1:], grad

    runs = [
        minimize(
            loss,
            np.r_[a, np.zeros(x.shape[1] - 1)],
            jac=True,
            method="L-BFGS-B",
            bounds=[(-10, 10)] * x.shape[1],
        )
        for a in [-3.0, 0.0, 3.0]
    ]
    return min((r for r in runs if r.success), key=lambda r: r.fun).x


def single(y):
    # A single receive view on either probe. Phase per pulse is dimensionless.
    assert y.ndim == 2 and y.shape[-1] == 32
    u = y[:, :4]
    q = u - u.mean(1, keepdims=True)
    c = lag(q[:, None])[:, 0]
    fraction = np.mean(abs(q) ** 2, 1) / np.maximum(1e-24, np.mean(abs(u) ** 2, 1))
    x = np.column_stack(
        [c.real, c.imag, abs(c), np.log(fraction.clip(1e-10)), np.angle(c)]
    )
    phase = np.angle(lag(filtered(y[:, None, 4:20])))
    z = (
        np.log((abs(np.fft.fft(y[:, 20:], axis=-1)[:, 1:]) ** 2).clip(min=1e-30))
        @ helmert(11).T
    )
    return x, phase, z[:, None], x


def terms(train, test, G, flip=False):
    # regional.utility averages over four views. Sum for the joint density ratio.
    proj = G.copy()
    if flip:
        proj[:, 0] *= -1
    return 4 * gain(utility(train, test, proj), ALPHA)


def train_gate(train, G):
    a, b = train
    r = np.r_[terms(b, a, G), terms(a, b, G)]
    f = np.vstack((a[-1], b[-1]))
    X = design(f)
    x = X(f)
    full = fit_gate(x, r)
    const = fit_gate(x[:, :1], r)
    return X, full, const


def evaluate(train, test, G, model):
    X, w, k = model
    joint = stack(*train)
    a = terms(joint, test, G)
    reverse = terms(joint, test, G, True)
    h = X(test[-1]) @ w
    n = len(G)
    p = expit(h)
    soft = mixture(a, h) / n
    hard = top(p, round(42 * len(h) / 275))
    # Permutation control keeps the distribution of weights in this block.
    rng = np.random.default_rng(318)
    shuffled = np.mean([mixture(a, rng.permutation(h)).mean() / n for _ in range(128)])
    return dict(
        shuffled=shuffled,
        always=a.mean() / n,
        constant=mixture(a, k[0]).mean() / n,
        soft=soft.mean(),
        flipped=mixture(reverse, h).mean() / n,
        hard=(hard * a).mean() / n,
        mean_weight=p.mean(),
        weight_range=np.quantile(p, [0.1, 0.9]).tolist(),
        gain_by_weight=[soft[idx].mean() for idx in np.array_split(p.argsort(), 5)],
        weights=p.tolist() if n == 4 else [],
        sites=len(h),
    )


def main(folder, cache):
    from resolve import extract

    source = {}
    scalar = []
    result = {}
    for key in ["Acq0", "Acq1"]:
        a = np.load(folder / (key + "beams.npz"))
        y, G = a["y"], a["matrix"]
        y = np.concatenate([y, np.load(folder / (key + "beams96.npz"))["y"]], -1)
        c = np.arange(len(y)) % 25
        train = [block(y, G, j, c < 11) for j in [0, 32]]
        model = train_gate(train, G)
        source[key] = (train, model, G, y[c >= 14])
        result[key] = dict(coef=model[1].tolist(), constant_logit=model[2][0])
        for j in (64, 96):
            result[key][str(j)] = evaluate(train, block(y, G, j, c >= 14), G, model)
        scalar.append(
            [single(y[c < 11, :, j : j + 32].reshape(-1, 32)) for j in (0, 32)]
        )
    g = np.ones((1, 1))
    train = [stack(a, b) for a, b in zip(*scalar)]
    model = train_gate(train, g)
    result["scalar"] = dict(
        coef=model[1].tolist(),
        constant_logit=model[2][0],
        mean=stack(*train)[-1].mean(0).tolist(),
        sd=stack(*train)[-1].std(0).tolist(),
    )
    for key, (_, _, _, y) in source.items():
        result["scalar"][key] = evaluate(
            train, single(y[:, :, 96:128].reshape(-1, 32)), g, model
        )
    # Frozen score and marginals. Use all tube locations before any power threshold.
    clips, _, _ = extract(cache, prefetch=False)
    for key, sl in [
        ("4 mm", slice(0, 800)),
        ("2 mm", slice(800, 1600)),
        ("Offset", slice(1600, 3200)),
        ("Baseline", slice(0, 1600)),
    ]:
        y = clips[0 if key == "Baseline" else 1, sl]
        result["scalar"][key] = {}
        for j in (0, 32, 64, 96):
            result["scalar"][key][str(j)] = evaluate(
                train, single(y[:, j : j + 32]), g, model
            )
    (OUT / "mixture_gate.json").write_text(
        json.dumps(result, allow_nan=False, indent=1) + "\n"
    )
    plot(result)


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.72), layout="constrained")
    for i, k in enumerate(["Acq0", "Acq1"]):
        im = ax[i].imshow(
            np.array(r[k]["96"]["weights"]).reshape(25, 11),
            extent=[2, 12, 26, 6],
            vmin=0,
            vmax=1,
            cmap="viridis",
            aspect="auto",
            interpolation="nearest",
        )
        ax[i].set(
            xlabel="Lateral position (mm)", ylabel="Depth (mm)", xticks=[2, 7, 12]
        )
        ax[i].set_title(
            "AB"[i] + "   Waterloo " + k, loc="left", fontsize=11, weight="bold"
        )
    fig.colorbar(im, ax=ax[:2], label="Coupled component weight", shrink=0.95)
    keys = ["4 mm", "2 mm", "Offset", "Baseline"]
    for j, (name, title, color) in enumerate(
        [
            ("always", "Always", "#344f73"),
            ("constant", "Constant mix", "#be692d"),
            ("soft", "Learned mix", "#008775"),
            ("flipped", "Flip phase", "#925071"),
        ]
    ):
        y = np.array([[q[name] for q in r["scalar"][key].values()] for key in keys])
        x = np.arange(len(keys)) + (j - 1.5) * 0.20
        ax[2].bar(x, y.mean(1), width=0.19, label=title, color=color)
        ax[2].scatter(np.repeat(x, 4), y.ravel(), s=8, c="black", alpha=0.55)
    ax[2].set(
        xticks=range(len(keys)), xticklabels=keys, ylabel="Log gain (nats / spectrum)"
    )
    ax[2].tick_params(axis="x", labelsize=8)
    ax[2].axhline(0, color="gray", lw=0.8)
    ax[2].set_title(
        "C   Resolve Stroke transfer", loc="left", fontsize=11, weight="bold"
    )
    ax[2].legend(
        frameon=False,
        fontsize=8,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
    )
    ax[2].spines[["right", "top"]].set_visible(False)
    fig.savefig(OUT / "mixture_gate.png", dpi=165)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
