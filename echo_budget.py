"""Twente optical scores across echo budgets with paired window shifts."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.special import softmax
import matplotlib.pyplot as plt
from iq_gain import evidence, scores, shifts, twente, TEST, iq, PUMPS

BUDGETS = [4, 8, 16, 32, 64]


def indices(half, length):
    if length not in BUDGETS or half not in (0, 1):
        raise ValueError("invalid anchor")
    # Keep every original four-echo target. Extend into the held-out interval.
    return (
        16 * half + 2 * np.arange(8)[:, None] + (1 - 2 * half) * np.arange(length // 4)
    )


def paired(rows, baseline):
    delta = []
    for a, b in zip(rows, baseline):
        if any(a[k] != b[k] for k in ("pump", "start", "n")):
            raise ValueError("target mismatch")
        delta.append(dict(a, shift_sum=np.subtract(a["shift_sum"], b["shift_sum"])))
    return {
        k: v
        for k, v in shifts(delta).items()
        if k in ("gain", "excess", "rank", "interval")
    }


def run(root):
    assert TEST == [384, 448]
    fits = json.loads((iq.OUT / "advective_iq.json").read_text())
    windows = [(p, k, *twente(root, p, k, True)) for p in PUMPS for k in TEST]
    blocks = []
    for p in PUMPS:
        x = np.concatenate(
            [np.load(root / f"ensemble{p}_{k}.npz")["u"] for k in TEST], axis=-1
        )
        blocks.append(np.stack(np.split(x, 32, axis=-1), axis=1))
    records = []
    for tag in ["Phase", "Advection"]:
        fields = []
        for i, F in enumerate(windows[0][3][:49]):
            a, v = evidence(
                np.concatenate([x[i] for x in blocks]), F, tag == "Advection"
            )
            fields.append((a.reshape(3, 32, -1), v))
        for mode in ["Optical", "Learned"]:
            for sigma in [7.5, 15.0, 30.0]:
                for pool in ["mean", "sum"]:
                    for length in BUDGETS:
                        folds = []
                        for j, (p, k, u, F, y, valid) in enumerate(windows):
                            fit = next(
                                f
                                for f in fits
                                if (f["tag"], f["mode"], f["pump"]) == (tag, mode, p)
                            )
                            idx = indices(j % 2, length)
                            offset = np.array(fit["offset"])
                            vals = []
                            for i, (a, v) in enumerate(fields):
                                mask = valid[i::49]
                                if not mask.any():
                                    continue
                                ll = a[j // 2, idx].sum(1)
                                if pool == "mean":
                                    ll /= idx.shape[1]
                                pred = softmax(offset + ll * fit["temp"], axis=1) @ v
                                err = ((pred - y[i::49])[mask] ** 2).sum(1)
                                vals.append(
                                    (
                                        *scores(
                                            ll,
                                            v,
                                            y[i::49],
                                            mask,
                                            offset,
                                            fit["temp"],
                                            sigma,
                                        ),
                                        err,
                                    )
                                )
                            s, c, d, kl, e = map(np.concatenate, zip(*vals))
                            folds.append(
                                dict(
                                    pump=p,
                                    start=k,
                                    n=len(s),
                                    shift_sum=s.sum(0).tolist(),
                                    contrast=float(c.sum()),
                                    valid_diff=float(d.sum()),
                                    kl=float(kl.sum()),
                                    sse=float(e.sum()),
                                )
                            )
                        if length == 4:
                            base = folds
                        agg = shifts(folds)
                        agg["rmse"] = np.sqrt(sum(f["sse"] for f in folds) / agg["n"])
                        per = [
                            shifts([f for f in folds if f["pump"] == p]) for p in PUMPS
                        ]
                        if sigma == 15:
                            print(
                                tag,
                                mode,
                                pool,
                                length,
                                *[
                                    round(agg[k], 6)
                                    for k in (
                                        "gain",
                                        "permuted",
                                        "excess",
                                        "rank",
                                        "contrast",
                                        "valid_diff",
                                        "rmse",
                                    )
                                ],
                                flush=True,
                            )
                        records.append(
                            dict(
                                tag=tag,
                                mode=mode,
                                sigma=sigma,
                                pool=pool,
                                echoes=length,
                                folds=folds,
                                summary=agg,
                                pumps=per,
                                vs4=paired(folds, base),
                            )
                        )
    (iq.OUT / "echo_budget.json").write_text(json.dumps(records, allow_nan=False))
    plot(records)


def plot(records):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for tag, c in zip(["Phase", "Advection"], ["#526888", "#007964"]):
        for pool in ["mean", "sum"]:
            sel = [
                r["summary"]
                for r in records
                if r["mode"] == "Optical"
                and r["tag"] == tag
                and r["sigma"] == 15
                and r["pool"] == pool
            ]
            for a, k, title in zip(
                ax,
                ["gain", "excess", "rmse"],
                [
                    "Gain over prior (bits)",
                    "Excess over shifts (bits)",
                    "Vector RMSE (mm/s)",
                ],
            ):
                a.plot(
                    range(5),
                    [r[k] for r in sel],
                    "o-" if pool == "mean" else "s--",
                    color=c,
                    label=tag + " / " + pool,
                    ms=4,
                )
                a.set(
                    title=title, xticks=range(5), xticklabels=BUDGETS, xlabel="Echoes"
                )
                a.spines[["top", "right"]].set_visible(False)
    for a in ax[:2]:
        a.axhline(0, color="#273043", lw=0.6)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(iq.OUT / "echo_budget.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
