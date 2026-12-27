"""Fit an adapter on earlier complete IQ packets without reading scanner metadata."""

from pathlib import Path
import sys, json
import numpy as np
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
    apply,
)
from spread_control import variants
from external_calibration import CASES


def split():
    z, x, t = np.indices((25, 25, 3))
    return ((x < 11) & (t < 2)).ravel(), ((x >= 14) & (t == 2)).ravel()


def adapt(y, s, f):
    support, test = split()
    par = train_adapter(f[support], logits(s[support]), mass(target(y[support])), 6)
    return apply(f[test], s[test], par)


def main(cache, folder):
    tubes, animal, _ = records(cache, folder)
    data = np.vstack([tubes, animal])
    runs = {}
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        train = []
        for m in [11, 12, 13]:
            y = packets(np.load(folder / f"iq{m}.npy"))
            s = predict(model, y[:, :4], {})["Frozen"]
            train.append((descriptors(y[:, :4]), logits(s), mass(target(y))))
        args = list(map(np.concatenate, zip(*train)))
        par = variants(train_adapter(*args, 6))["Half"]
        runs[seed] = {}
        for k in CASES:
            y = (
                packets(np.load(folder / f"iq{k}.npy"))
                if k.isdigit()
                else np.load(folder / f"{k}.npy").reshape(1875, 32)
            )
            _, test = split()
            pred = predict(model, y[:, :4], {"Half": par})
            online = adapt(y, pred["Frozen"], descriptors(y[:, :4]))
            q = {name: v[test] for name, v in pred.items()}
            q["Local"] = online
            truth = target(y[test])
            runs[seed][k] = {name: evaluate(v, truth) for name, v in q.items()}
            print(seed, k, flush=True)

    def mean(keys):
        return {
            name: {
                stat: float(
                    np.mean([run[k][name][stat] for k in keys for run in runs.values()])
                )
                for stat in runs[771]["17"][name]
            }
            for name in q
        }

    report = dict(
        mice=mean(CASES[:3]),
        waterloo=mean(CASES[3:]),
        files={k: mean([k]) for k in CASES},
        runs=runs,
    )
    (OUT / "online.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
