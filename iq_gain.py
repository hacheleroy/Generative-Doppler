"""Held-out velocity log scores and temporally shifted four-echo controls."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, log_softmax
import matplotlib.pyplot as plt
from advective_iq import components, logprob, twente, TEST, iq, PUMPS


def evidence(u, F, motion):
    if u.shape[1:] != (9, 2, 4):
        raise ValueError("four echoes required")
    x = u.reshape(-1, 3, 3, 2, 4)
    scale = np.sqrt((abs(x) ** 2).mean((1, 2, 4), keepdims=True)).clip(1e-14)
    x = (x / scale).transpose(3, 4, 2, 0, 1).reshape(2, 12, len(x), 3)
    v, b, t = components(F, motion)
    k = b[:, :, :12, :12] + t[:, :, :12, :12] + 0.05 * np.eye(12)
    return logprob(k, x), v


def scores(ll, v, y, valid, offset, temp, sigma):
    # Shapes are [packet, mixture state]. A site has eight packets per window.
    index = np.where(valid)[0]
    prior = log_softmax(offset)
    post = log_softmax(offset + temp * ll, axis=1)
    g = -0.5 * (((y[index, None] - v[None]) / sigma) ** 2).sum(2)
    base = logsumexp(prior + g, axis=1)
    pair = logsumexp(g[:, None] + post[None], axis=2)
    gains = (pair - base[:, None]) / np.log(2)
    shift = (index[:, None] + np.arange(len(ll))) % len(ll)
    aligned = np.take_along_axis(gains, shift, axis=1)
    contrast = (
        pair[np.arange(len(index)), index] - logsumexp(pair, axis=1) + np.log(len(ll))
    ) / np.log(2)
    paired = gains[np.arange(len(index)), index]
    valid_diff = paired - gains[:, index].mean(1)
    kl = (np.exp(post[index]) * (post[index] - prior)).sum(1) / np.log(2)
    return aligned, contrast, valid_diff, kl


def shifts(rows):
    # Enumerate synchronized cyclic shifts independently across windows.
    n = sum(r["n"] for r in rows)
    d = np.zeros(1)
    for r in rows:
        d = (d[:, None] + np.asarray(r["shift_sum"])[None, :]).ravel()
    d = d / n
    return dict(
        n=n,
        gain=float(d[0]),
        permuted=float(d.mean()),
        excess=float(d[0] - d.mean()),
        rank=float((d >= d[0] - 1.0e-12).mean()),
        count=len(d),
        interval=np.quantile(d, [0.025, 0.975]).tolist(),
        **{k: sum(r[k] for r in rows) / n for k in ["contrast", "valid_diff", "kl"]}
    )


def run(root):
    fits = json.loads((iq.OUT / "advective_iq.json").read_text())
    windows = [(p, k, *twente(root, p, k, True)) for p in PUMPS for k in TEST]
    records = []
    for tag in ["Phase", "Advection"]:
        fields = []
        for i, F in enumerate(windows[0][3][:49]):
            x = np.concatenate([u[i::49, ..., :4] for _, _, u, *_ in windows])
            a, v = evidence(x, F, tag == "Advection")
            fields.append((a.reshape(len(windows), 8, -1), v))
        for mode in ["Optical", "Learned"]:
            for sigma in [7.5, 15.0, 30.0]:
                folds = []
                for j, (p, k, u, F, y, valid) in enumerate(windows):
                    fit = next(
                        f
                        for f in fits
                        if (f["tag"], f["mode"], f["pump"]) == (tag, mode, p)
                    )
                    vals = [
                        scores(
                            a[j],
                            v,
                            y[i::49],
                            valid[i::49],
                            np.array(fit["offset"]),
                            fit["temp"],
                            sigma,
                        )
                        for i, (a, v) in enumerate(fields)
                        if valid[i::49].any()
                    ]
                    s, c, d, kl = map(np.concatenate, zip(*vals))
                    folds.append(
                        dict(
                            pump=p,
                            start=k,
                            n=len(s),
                            shift_sum=s.sum(0).tolist(),
                            contrast=float(c.sum()),
                            valid_diff=float(d.sum()),
                            kl=float(kl.sum()),
                        )
                    )
                agg = shifts(folds)
                per = [shifts([f for f in folds if f["pump"] == p]) for p in PUMPS]
                print(
                    tag,
                    mode,
                    sigma,
                    {
                        k: round(agg[k], 6)
                        for k in [
                            "gain",
                            "permuted",
                            "excess",
                            "rank",
                            "contrast",
                            "valid_diff",
                            "kl",
                        ]
                    },
                    flush=True,
                )
                records.append(
                    dict(
                        tag=tag,
                        mode=mode,
                        sigma=sigma,
                        folds=folds,
                        summary=agg,
                        pumps=per,
                    )
                )
    (iq.OUT / "iq_gain.json").write_text(json.dumps(records, allow_nan=False))
    plot(records)


def plot(records):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, mode, c) in enumerate(
        [
            ("Phase", "Optical", "#526888"),
            ("Advection", "Optical", "#007964"),
        ]
    ):
        r = next(
            r
            for r in records
            if r["sigma"] == 15 and r["tag"] == tag and r["mode"] == mode
        )
        for i, (a, key, title) in enumerate(
            zip(
                ax,
                ["gain", "excess", "contrast"],
                [
                    "Gain over velocity prior",
                    "Gain over shifted IQ",
                    "Eight-way matching score",
                ],
            )
        ):

            groups = r["pumps"] + [r["summary"]]
            x = np.arange(len(groups)) + (j - 0.5) * 0.32
            a.bar(
                x,
                [g[key] * 1000 for g in groups],
                0.30,
                label=tag + " / optical calibration",
                color=c,
            )
            if i == 1:
                for pos, g in zip(x, groups):
                    lo, hi = (np.asarray(g["interval"]) - g["permuted"]) * 1000
                    a.plot(
                        [pos, pos], [lo, hi], color="#2a3645", lw=1, marker="_", ms=5
                    )
            a.axhline(0, color="#273043", lw=0.6)
            a.set(
                xticks=range(4),
                xticklabels=PUMPS + ["All"],
                title=title,
                xlabel="Excluded pump setting",
                ylabel="Millibits per target",
            )
            a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(iq.OUT / "iq_gain.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
