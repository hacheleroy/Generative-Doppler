"""Fixed optical targets across temporal budgets and spatial supports on Twente."""

import json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from optical_resolution import (
    prepare,
    load_window,
    spatial,
    fit,
    assess,
    aggregate,
    AP,
    SIZES,
    TRAIN,
    TEST,
    PUMPS,
    iq,
)
from optical_resolution import center, select
from echo_budget import indices, BUDGETS
from ensemble64 import prepare as cache_window

# The first packet of every context is always the optical target packet.
# Training start 192 contributes IQ context only.
PAIRS = {
    0: (0, 0),
    64: (0, 1),
    128: (128, 0),
    256: (192, 1),
    384: (384, 0),
    448: (384, 1),
}


def inputs(root):
    for p in PUMPS:
        for k in [*TRAIN, 192, *TEST]:
            if not (root / f"ensemble{p}_{k}.npz").exists():
                cache_window(root, p, k)
    prepare(root)
    attr = {}
    labels = {}
    for p in PUMPS:
        for k in [*TRAIN, 192, *TEST]:
            u = np.load(root / f"ensemble{p}_{k}.npz")["u"]
            a, b = [
                spatial(np.stack(np.split(u, 8, axis=-1))[..., j : j + 4])
                for j in (0, 4)
            ]
            attr[p, k] = {
                ap: np.stack([a[ap], b[ap]], axis=1).reshape(16, 49, -1) for ap in AP
            }
            if k != 192:
                labels[p, k] = load_window(root, p, k)[1:]
    return attr, labels


def window(attr, labels, p, k, length, mode):
    first, half = PAIRS[k]
    ind = indices(half, length)
    feats = {}
    for ap in AP:
        a = np.concatenate([attr[p, first][ap], attr[p, first + 64][ap]])[ind]
        if mode == "Mean" or length == 4:
            feats[ap] = a.mean(1)
        elif mode == "Context":
            feats[ap] = np.concatenate([a[:, 0], a[:, 1:].mean(1)], axis=-1)
        else:
            raise ValueError(mode)
    return (feats, *labels[p, k])


def summarize(rows):
    # Keep the original six independent cyclic shifts for direct comparison.
    # Also shift both windows of each pump together as their inputs may overlap.
    s = aggregate(rows)
    joint = np.zeros(1)
    for p in PUMPS:
        u = sum(np.array(r["skill"]) for r in rows if r["pump"] == p)
        joint = (joint[:, None] + u).ravel()
    s.update(
        coupled_rank=float((joint >= joint[0] - 1e-9).mean()), coupled_count=len(joint)
    )
    return s


def shift_context(win, n, ap, beta):
    # Hold the prediction from the target packet fixed and only rotate the
    # context terms. Recenter after each shift on the identical optical mask.
    x, v, _ = win
    mask = select(win, n, True)
    y = center(v[n].mean(1), mask)
    a, b = np.split(x[ap], 2, axis=-1)
    u, w = np.split(beta, 2)
    pred = np.stack(
        [center(a @ u + np.roll(b @ w, -k, axis=0), mask) for k in range(8)]
    )
    return ((2 * y - pred) * pred).sum((1, 2)).tolist()


def run(root):
    attr, labels = inputs(root)
    result = []
    for length in BUDGETS:
        for mode in ["Mean", "Context"]:
            data = {
                (p, k): window(attr, labels, p, k, length, mode)
                for p in PUMPS
                for k in TRAIN + TEST
            }
            for strict in [False, True]:
                for n in SIZES:
                    for ap in AP:
                        rows = []
                        for p in PUMPS:
                            beta = fit(
                                [data[q, k] for q in PUMPS if q != p for k in TRAIN],
                                n,
                                ap,
                                strict,
                            )
                            for k in TEST:
                                rows.append(
                                    dict(
                                        pump=p,
                                        start=k,
                                        **assess(data[p, k], n, ap, beta, True),
                                    )
                                )
                                if mode == "Context" and length > 4:
                                    rows[-1]["context"] = shift_context(
                                        data[p, k], n, ap, beta
                                    )
                        summary = summarize(rows)
                        if "context" in rows[0]:
                            shifted = summarize(
                                [dict(r, skill=r["context"]) for r in rows]
                            )
                            assert np.isclose(shifted["fraction"], summary["fraction"])
                            summary.update(
                                context_rank=shifted["rank"],
                                context_coupled=shifted["coupled_rank"],
                                context_gain=shifted["aligned"],
                            )
                        per = {
                            p: aggregate([r for r in rows if r["pump"] == p])
                            for p in PUMPS
                        }
                        result.append(
                            dict(
                                length=length,
                                mode=mode,
                                strict_train=strict,
                                size=n,
                                ap=ap,
                                folds=rows,
                                summary=summary,
                                pumps=per,
                            )
                        )
                        if ap == "Smooth":
                            print(
                                length,
                                mode,
                                strict,
                                n,
                                *[
                                    round(summary[k], 5)
                                    for k in [
                                        "fraction",
                                        "rmse",
                                        "rank",
                                        "coupled_rank",
                                    ]
                                ],
                            )
    (iq.OUT / "scale_budget.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(result):
    fig, ax = plt.subplots(
        2, 3, figsize=(11.5, 5.75), layout="constrained", sharex=True
    )
    for i, strict in enumerate([False, True]):
        for j, n in enumerate(SIZES):
            b = ax[i, j]
            for mode, c in [("Mean", "#915328"), ("Context", "#006d72")]:
                rows = [
                    r["summary"]
                    for r in result
                    if r["size"] == n
                    and r["ap"] == "Smooth"
                    and r["mode"] == mode
                    and r["strict_train"] == strict
                ]
                b.plot(
                    range(5),
                    [100 * r["fraction"] for r in rows],
                    marker="o" if mode == "Mean" else "s",
                    label=mode,
                    color=c,
                    lw=2,
                    ms=5,
                )
            b.axhline(0, color="#444444", lw=0.8, ls="--")
            b.set(xticks=range(5), xticklabels=BUDGETS)
            if i == 0:
                b.set_title(f"{30*n/338:.2f} mm optical width")
            if i == 1:
                b.set_xlabel("Echoes")
            if j == 0:
                b.set_ylabel(
                    ("Common train + test" if strict else "Common test") + "\nSkill (%)"
                )
            b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )
    fig.savefig(iq.OUT / "scale_budget.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
