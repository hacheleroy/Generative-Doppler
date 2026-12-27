"""Control how much a prefix-based adapter may change predictive logit spread."""

import json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from prefix_adapter import (
    OUT,
    packets,
    fit,
    features,
    target,
    records,
    descriptors,
    logits,
    mass,
    train_adapter,
    predict,
    evaluate,
)


def variants(adapter):
    mu, sd, w = adapter
    return {
        name: (mu, sd, w * np.array([1.0, factor]))
        for name, factor in [("Shift", 0.0), ("Half", 0.5), ("Full", 1.0)]
    }


def main(cache, mice):
    tubes, animal, _ = records(cache, mice)
    data = np.vstack([tubes, animal])
    runs = {}
    load = lambda m: packets(np.load(mice / f"iq{m}.npy"))
    cases = {
        f"{m}-{i}": str(m) + suffix
        for m in (14, 15, 16)
        for i, suffix in [(1, ""), (2, "_repeat")]
    }
    later = {"16-3": "16_acq3", "16-4": "16_acq4"}
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        train = []
        for m in [11, 12, 13]:
            y = load(m)
            s = predict(model, y[:, :4], {})["Frozen"]
            train.append((descriptors(y[:, :4]), logits(s), mass(target(y))))
        params = train_adapter(*map(np.concatenate, zip(*train)), 6)
        runs[seed] = {}
        for key, file in {**cases, **later}.items():
            y = load(file)
            pred = predict(model, y[:, :4], variants(params))
            p = target(y)
            runs[seed][key] = {k: evaluate(v, p) for k, v in pred.items()}
            print(seed, key, flush=True)

    def mean(keys):
        return {
            k: {
                stat: float(
                    np.mean([r[i][k][stat] for i in keys for r in runs.values()])
                )
                for stat in runs[771]["14-1"][k]
            }
            for k in pred
        }

    rows = {key: mean([key]) for key in {**cases, **later}}
    base = json.loads((OUT / "prefix_adapter.json").read_text())["by_acquisition"]
    for k in cases:
        assert np.isclose(rows[k]["Full"]["crps"], base[k]["Prefix"]["crps"], atol=1e-6)
    report = dict(original=mean(cases), later=mean(later), cases=rows, seeds=runs)
    (OUT / "spread_control.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    for a, key, title in zip(
        ax,
        ["crps", "coverage", "interval_score"],
        ["A   Positive power CRPS", "B   Coverage at 90%", "C   Interval score"],
    ):
        for j, (tag, c) in enumerate(
            zip(pred, ["#3f5477", "#c27131", "#00796b", "#985688"])
        ):
            a.scatter(
                np.arange(8) + 0.16 * (j - 1.5),
                [row[tag][key] for row in rows.values()],
                label=tag,
                color=c,
                s=28,
                marker=["o", "v", "s", "D"][j],
            )
        a.axvline(5.5, color=".65", ls=":")
        a.set(
            xticks=np.arange(8),
            xticklabels=list(rows),
            xlabel="Mouse and recording",
            title=title,
        )
        a.tick_params(axis="x", rotation=35)
        a.spines[["top", "right"]].set_visible(False)
    ax[1].axhline(0.9, ls="--", color=".3")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=4,
        frameon=False,
    )
    fig.savefig(OUT / "spread_control.png", dpi=154)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
