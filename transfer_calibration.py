"""Calibrate positive-frequency mass while preserving the joint spectral draws."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
import matplotlib.pyplot as plt
from compare_matching import records, features, target, fit, draw, calibration, OUT

ORDER = ["4 mm", "2 mm", "Disk", "Mouse 11", "Mouse 12"]


def group(name):
    return "Tubes" if name.endswith("mm") else name


def split(name, n):
    # All packets from the same spatial location belong to one partition.
    packets = 4 if group(name) == "Tubes" else 1 if name == "Disk" else 3
    assert n % packets == 0
    k = n // packets
    return slice(0, (k // 4) * packets), slice(((k + 2) // 3) * packets, None)


def mass(x):
    return x[..., :13].sum(-1)


def logits(x):
    return logit(mass(x).clip(1e-10, 1 - 1e-10))


def residuals(s, p):
    lo, mid, hi = np.quantile(logits(s), [0.05, 0.5, 0.95], axis=1)
    z = logits(p) - mid
    return abs(z) / np.maximum(1e-8, np.where(z > 0, hi - mid, mid - lo))


def multiplier(a):
    rank = min(len(a), int(np.ceil((len(a) + 1) * 0.9)))
    return float(np.sort(a)[rank - 1])


def scale(s, k):
    z = logits(s)
    mid = np.median(z, axis=1, keepdims=True)
    desired = expit(mid + k * (z - mid))

    def band(x, total):
        return x * (total[..., None] / x.sum(-1, keepdims=True))

    return np.concatenate(
        [band(s[..., :13], desired), band(s[..., 13:], 1 - desired)], -1
    )


def calibrators(name, ref):
    other = [a for key, a in ref.items() if group(name) != group(key)]
    return dict(
        Frozen=1.0,
        Transfer=multiplier(np.concatenate(other)),
        Local=multiplier(ref[name]),
    )


def study(cache, mice):
    tubes, animal, test = records(cache, mice)
    data = np.vstack([tubes, animal])
    results = {}
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        ref = {}
        held = {}
        for name in ORDER:
            y = test[name]
            s = draw(model, features(y[:, :4]), np.random.default_rng(413))
            p = target(y)
            a, b = split(name, len(y))
            ref[name] = residuals(s[a], p[a])
            held[name] = (s[b].copy(), p[b])
        rows = {}
        for name, (s, p) in held.items():
            row = dict(calibration=len(ref[name]), test=len(p))
            for key, k in calibrators(name, ref).items():
                row[key] = dict(scale=k, **calibration(scale(s, k), p))
            rows[name] = row
            print(
                seed,
                name,
                [round(row[m]["coverage"], 4) for m in ["Frozen", "Transfer", "Local"]],
                flush=True,
            )
        results[seed] = rows
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "transfer.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.8), layout="constrained")
    for axis, key, title in zip(
        ax,
        ["coverage", "interval_score", "energy"],
        ["A   Coverage at 90%", "B   Interval score", "C   Spectral energy score"],
    ):
        for i, (tag, c) in enumerate(
            zip(["Frozen", "Transfer", "Local"], ["#495c7d", "#c46b39", "#087971"])
        ):
            v = np.array([[r[n][tag][key] for n in ORDER] for r in results.values()])
            avg = v.mean(0)
            axis.bar(
                np.arange(5) + 0.25 * (i - 1),
                avg,
                0.24,
                color=c,
                label=tag,
                yerr=[avg - v.min(0), v.max(0) - avg],
                capsize=1.5,
            )
        axis.set_xticks(np.arange(5), ORDER, rotation=35, ha="right")
        axis.set_title(title)
        axis.spines[["top", "right"]].set_visible(False)
    ax[0].axhline(0.9, color=".2", ls=":")
    ax[0].set_ylim(0.5, 1.03)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False
    )
    fig.savefig(OUT / "transfer.png", dpi=150)


if __name__ == "__main__":
    study(Path(sys.argv[1]), Path(sys.argv[2]))
