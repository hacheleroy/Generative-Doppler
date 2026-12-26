"""Frozen four-echo flow. Compare pooled and coherence-stratified calibration."""

from pathlib import Path
import json, sys
import numpy as np
import matplotlib.pyplot as plt
from transfer_calibration import (
    records,
    features,
    target,
    fit,
    draw,
    calibration,
    OUT,
    scale,
    multiplier,
    residuals,
    split,
    mass,
)

METHODS = ["Frozen", "Pooled", "Stratified"]


def coherence(prefix):
    if prefix.shape[1] != 4:
        raise ValueError("Expected exactly four IQ samples")
    a, b = prefix[:, :3], prefix[:, 1:]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return abs((a.conj() * b).sum(1)) / denom.clip(min=1e-30)


def learn(c, err):
    edges = np.quantile(c, [1 / 3, 2 / 3])
    group = np.digitize(c, edges)
    pooled = multiplier(err)
    ks = [
        multiplier(err[group == i]) if np.any(group == i) else pooled for i in range(3)
    ]
    return dict(
        edges=edges.tolist(), pooled=float(pooled), scales=np.asarray(ks).tolist()
    )


def apply(s, prefix, params):
    j = np.digitize(coherence(prefix), params["edges"])
    k = np.array(params["scales"])[j, None]
    return j, dict(Frozen=s, Pooled=scale(s, params["pooled"]), Stratified=scale(s, k))


def score(samples, p, j):
    row = calibration(samples, p)
    lo, hi = np.quantile(mass(samples), [0.05, 0.95], axis=1)
    ok = (lo <= mass(p)) & (mass(p) <= hi)
    row["coverage_by_group"] = [float(ok[j == i].mean()) for i in range(3)]
    row["worst_gap90"] = max(abs(a - 0.9) for a in row["coverage_by_group"])
    return row


def experiment(cache, mice):
    tubes, animal, test = records(cache, mice)
    data = np.vstack([tubes, animal])
    checks = json.loads((OUT / "heldout13.json").read_text())
    allrows = {}
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        predict = lambda prefix: draw(
            model, features(prefix), np.random.default_rng(413)
        )
        refs = []
        for m in (11, 12):
            key = f"Mouse {m}"
            y = test[key]
            a, _ = split(key, len(y))
            refs.append(
                (coherence(y[a, :4]), residuals(predict(y[:, :4])[a], target(y[a])))
            )
        params = learn(*map(np.concatenate, zip(*refs)))
        assert np.isclose(params["pooled"], checks[str(seed)]["scale"], atol=1e-5)
        rows = {}
        for m in (13, 14, 15, 16):
            y = (
                np.load(mice / f"iq{m}.npy")[4::8, 4::8, :96]
                .reshape(-1, 32)
                .astype(complex)
            )
            prefix = y[:, :4]
            j, pred = apply(predict(prefix), prefix, params)
            p = target(y)
            row = {name: score(s, p, j) for name, s in pred.items()}
            if m == 13:
                assert np.isclose(
                    row["Pooled"]["coverage"],
                    checks[str(seed)]["Transfer"]["coverage"],
                    atol=0.001,
                )
            row["counts"] = np.bincount(j, minlength=3).tolist()
            rows[m] = row
            print(seed, m, [round(row[k]["coverage"], 4) for k in METHODS], flush=True)
        allrows[seed] = dict(params=params, results=rows)
    return allrows


def means(allrows, mice):
    return {
        name: {
            metric: float(
                np.mean(
                    [
                        a["results"][m][name][metric]
                        for m in mice
                        for a in allrows.values()
                    ]
                )
            )
            for metric in [
                "coverage50",
                "coverage80",
                "coverage90",
                "mean_gap",
                "width",
                "interval_score",
                "energy",
                "worst_gap90",
            ]
        }
        for name in METHODS
    }


def main(cache, mice):
    rows = experiment(cache, mice)
    stats = {m: means(rows, [m]) for m in [13, 14, 15, 16]}
    combined = means(rows, [14, 15, 16])
    print(combined)
    report = dict(
        calibration_mice=[11, 12],
        reference_mouse=13,
        new_mice=[14, 15, 16],
        new_mean=combined,
        means=stats,
        seeds=rows,
    )
    (OUT / "coherence.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(10.7, 3.65), layout="constrained")
    x = np.arange(4)
    for axis, k, label in zip(
        ax,
        ["coverage90", "worst_gap90", "interval_score"],
        ["A   Coverage at 90%", "B   Worst group error (pp)", "C   Interval score"],
    ):
        for a, (name, col) in enumerate(
            zip(METHODS, ["#465e80", "#c2682e", "#05796e"])
        ):
            v = np.array([s[name][k] for s in stats.values()]) * (
                100 if k == "worst_gap90" else 1
            )
            axis.scatter(
                x + 0.18 * (a - 1),
                v,
                c=col,
                label=name,
                s=35,
                marker=["o", "s", "D"][a],
            )
        axis.axvline(0.5, color=".75", ls=":")
        axis.set(
            title=label, xticks=x, xticklabels=["13", "14", "15", "16"], xlabel="Mouse"
        )
        axis.spines[["top", "right"]].set_visible(False)
    ax[0].axhline(0.9, color=".25", ls="--", lw=1)
    ax[1].set_ylim(bottom=0)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=3,
        frameon=False,
    )
    fig.savefig(OUT / "coherence.png", dpi=156)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
