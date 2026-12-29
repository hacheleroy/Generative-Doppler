"""Pump-cross-fitted novelty detection and abstention before four-echo distillation."""

from pathlib import Path
import sys, json
import numpy as np
import torch
import matplotlib.pyplot as plt
from transfer_trust import (
    Trust,
    combine,
    source,
    TRAIN,
    TEST,
    PUMPS,
    iq,
    HOLDOUT,
    distill,
    maps,
    sites,
    student,
    summarize,
    summarize_rows,
    observe,
    patches,
)


def features(v, x):
    return np.column_stack((x, np.log1p(np.linalg.norm(v, axis=-1))))


def novelty(bank, x):
    return Trust.distance(x, bank, bank.std(0).clip(0.01))


class Select:
    def __init__(self, windows):
        groups = {p: combine(rows) for p, rows in windows.items()}
        self.net = Trust(groups)
        banks = {p: features(*d[:2]) for p, d in groups.items()}
        self.bank = np.vstack(list(banks.values()))
        folds = []
        for p, rows in windows.items():
            support = np.vstack([b for k, b in banks.items() if k != p])
            folds.extend(novelty(support, features(v, x)) for v, x, _ in rows)
        self.local = float(np.quantile(np.concatenate(folds), 0.95))
        self.batch = float(np.quantile([np.median(d) for d in folds], 0.95))
        self.history = []

    def predict(self, v, x):
        pred, p, _ = self.net.predict(v, x)
        score = novelty(self.bank, features(v, x))
        active = score <= self.local
        accept = bool(np.median(score) <= self.batch)
        self.history.append(
            dict(
                score=score.tolist(),
                batch=accept,
                local=self.local,
                threshold=self.batch,
            )
        )
        raw = pred["Original"]
        result = {k: pred[k] for k in ("Original", "Corrected", "Gated")}
        result["Local"] = np.where(active[:, None], pred["Corrected"], raw)
        result["Selective"] = result["Local"] if accept else raw
        result["Hybrid"] = np.where((active & accept)[:, None], pred["Gated"], raw)
        return result, p, (active & accept).astype(float)


def audit(net, data):
    v, x, y = data
    methods, _, _ = net.predict(v, x)
    return dict(
        **net.history[-1],
        **{k: ((a - y) ** 2).sum(1).tolist() for k, a in methods.items()}
    )


def run(root):
    torch.set_num_threads(1)
    groups = {p: [source(root, p, k) for k in TRAIN] for p in PUMPS}
    optical = []
    for p in PUMPS:
        net = Select({q: v for q, v in groups.items() if q != p})
        for k in TEST:
            optical.append(dict(pump=p, start=k, **audit(net, source(root, p, k))))
    net = Select(groups)

    def load(key):
        d = np.load(root / (key + "beams.npz"))
        return d["y"][:, [0, 3]], d["matrix"][[0, 3]] / 1000

    extra = ("Acq0", "Acq1")
    forecast, early = {}, {}
    for key in HOLDOUT + extra:
        forecast[key], _ = distill(net, *load(key))
        early[key] = net.history[-2:]
    rows, check = [], {}
    old = json.loads((iq.OUT / "transfer_trust.json").read_text())
    for key in HOLDOUT + extra:
        v, _ = maps(root, key)
        for i, pred in enumerate(forecast[key], 1):
            grid, _, _ = sites(root, key, i)
            sel = (grid // 25 - 1) * 23 + grid % 25 - 1
            truth = torch.tensor(v[i, grid] * 1000, dtype=torch.double)
            start = [32, 64, 80][i]
            row = dict(
                key=key,
                start=start,
                speed=np.linalg.norm(truth.numpy(), axis=1).tolist(),
            )
            ref = next(
                r for r in old["students"] if r["key"] == key and r["start"] == start
            )
            for tag, (m, c) in pred.items():
                row[tag] = summarize(*student((m[sel], c), truth), truth)
                if tag in ref:
                    np.testing.assert_allclose(
                        row[tag]["sq"], ref[tag]["sq"], rtol=1.0e-6, atol=1.0e-8
                    )
            rows.append(row)
        u, F = load(key)
        check[key] = audit(
            net, (*observe(patches(u[..., 64:96])[1][sel], F), truth.numpy())
        )
    (iq.OUT / "teacher_abstention.json").write_text(
        json.dumps(
            dict(optical=optical, early=early, students=rows, late=check),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for j, key in enumerate(HOLDOUT + extra):
        r = early[key]
        print(
            key,
            [
                (
                    round(np.median(a["score"]) / a["threshold"], 3),
                    float(np.mean(np.asarray(a["score"]) <= a["local"])),
                    a["batch"],
                )
                for a in r
            ],
        )
        ax[0].scatter(
            [j - 0.1, j + 0.1],
            [np.median(a["score"]) / a["threshold"] for a in r],
            color=["#48789d", "#007964"],
        )
    ax[0].set(
        xticks=range(6),
        xticklabels=[k[3:] for k in HOLDOUT + extra],
        xlabel="Waterloo acquisition",
        title="Median novelty / cutoff",
    )
    ax[0].axhline(1, color=".4", ls="--")
    groups = [optical, [check[k] for k in HOLDOUT], [check[k] for k in extra]]
    for j, (tag, c) in enumerate(
        zip(
            ["Original", "Corrected", "Gated", "Local", "Selective", "Hybrid"],
            ["#748baa", "#bb7538", "#aa87b2", "#489db0", "#007964", "#41475f"],
        )
    ):
        teacher = [
            np.sqrt(np.mean(np.concatenate([a[tag] for a in g]))) for g in groups
        ]
        students = [
            summarize_rows([r for r in rows if r["key"] in keys], tag, "speed")
            for keys in [HOLDOUT, extra]
        ]
        print(tag, np.round(teacher, 3), np.round(students, 4))
        for a, val in zip(ax[1:], [teacher, [s[1] for s in students]]):
            a.bar(np.arange(len(val)) + 0.14 * (j - 2.5), val, 0.14, label=tag, color=c)
    ax[1].set(
        xticks=range(3),
        xticklabels=["Twente", "Waterloo", "Dev."],
        title="Teacher RMSE (mm/s)",
    )
    ax[2].set(
        xticks=range(2), xticklabels=["Waterloo", "Dev."], title="Four-echo RMSE (mm/s)"
    )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=6,
        frameon=False
    )
    fig.savefig(iq.OUT / "teacher_abstention.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
