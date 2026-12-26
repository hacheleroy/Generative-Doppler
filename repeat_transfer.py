"""Use earlier recordings to correct spectral spread on acquisition 2."""

import json, sys
from pathlib import Path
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
)
from repeat_iq import SECOND


def packets(movie):
    return movie[4::8, 4::8, :96].reshape(-1, 32).astype(complex)


def earlier_scale(model, y):
    a, _ = split("Mouse", len(y))
    pred = draw(model, features(y[a, :4]), np.random.default_rng(413))
    return multiplier(residuals(pred, target(y[a])))


def forecasts(model, prefix, pooled, earlier):
    s = draw(model, features(prefix), np.random.default_rng(413))
    return {"Frozen": s, "Pooled": scale(s, pooled), "Same mouse": scale(s, earlier)}


def main(cache, mice):
    first = json.loads((OUT / "coherence.json").read_text())
    tubes, animal, _ = records(cache, mice)
    data = np.vstack([tubes, animal])
    runs = {}
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        pooled = first["seeds"][str(seed)]["params"]["pooled"]
        rows = {}
        for m in SECOND:
            k = earlier_scale(model, packets(np.load(mice / f"iq{m}.npy")))
            y = packets(np.load(mice / f"iq{m}_repeat.npy"))
            pred = forecasts(model, y[:, :4], pooled, k)
            truth = target(y)
            rows[m] = dict(
                scale=k, results={key: calibration(s, truth) for key, s in pred.items()}
            )
            print(
                seed,
                m,
                k,
                [round(a["coverage"], 3) for a in rows[m]["results"].values()],
                flush=True,
            )
        runs[seed] = rows
    avg = {
        m: {
            tag: {
                key: float(
                    np.mean([row[m]["results"][tag][key] for row in runs.values()])
                )
                for key in runs[771][m]["results"][tag]
            }
            for tag in pred
        }
        for m in SECOND
    }
    (OUT / "repeat.json").write_text(
        json.dumps(dict(means=avg, seeds=runs), indent=2, allow_nan=False) + "\n"
    )
    plot(first["means"], avg)


def plot(first, avg):
    fig, ax = plt.subplots(1, 3, figsize=(10.7, 3.6), layout="constrained")
    for i, (axis, k, label) in enumerate(
        zip(
            ax,
            ["coverage", "coverage", "interval_score"],
            [
                "A   First acquisition",
                "B   Second acquisition",
                "C   Second interval score",
            ],
        )
    ):
        names = ["Frozen", "Pooled", "Stratified" if i == 0 else "Same mouse"]
        for j, tag in enumerate(names):
            val = [
                first[str(m)][tag]["coverage90"] if i == 0 else avg[m][tag][k]
                for m in SECOND
            ]
            axis.scatter(
                np.arange(3) + 0.17 * (j - 1),
                val,
                color={
                    "Frozen": "#465e80",
                    "Pooled": "#c2682e",
                    "Stratified": "#7953a0",
                    "Same mouse": "#05796e",
                }[tag],
                label=tag if i == 0 or j == 2 and i == 1 else None,
                s=42,
                marker=["o", "s", "D"][j],
            )
        axis.set(
            title=label, xticks=np.arange(3), xticklabels=list(SECOND), xlabel="Mouse"
        )
        axis.spines[["top", "right"]].set_visible(False)
        if i < 2:
            axis.axhline(0.9, color=".3", ls="--", lw=1)
            axis.set_ylabel("Coverage at 90%")
    bounds = [a.get_ylim() for a in ax[:2]]
    for a in ax[:2]:
        a.set_ylim(min(b[0] for b in bounds), max(b[1] for b in bounds))
    fig.legend(loc="outside lower center", ncols=4, frameon=False)
    fig.savefig(OUT / "repeat.png", dpi=156)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
