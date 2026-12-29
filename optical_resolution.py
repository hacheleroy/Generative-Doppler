"""Estimate reproducible optical fluctuation energy and held-out four-echo skill."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import uniform_filter, gaussian_filter
import matplotlib.pyplot as plt
from registered_flow import acquire, SCALE, DT
from local_mixture import features, TRAIN, TEST, PUMPS, iq

SIZES = [21, 41, 61]


def displacement(a, b, size):
    h = size // 2
    # Normalized template matching. variable template, 20-pixel search.
    y, x = np.meshgrid(np.arange(135, 346, 35), np.arange(225, 436, 35), indexing="ij")

    def windows(u, n):
        return np.lib.stride_tricks.sliding_window_view(u, (2 * n + 1, 2 * n + 1))[
            y.ravel() - n, x.ravel() - n
        ]

    patch = windows(a, h).copy()
    patch -= patch.mean((1, 2), keepdims=True)
    dot = fftconvolve(
        windows(b, h + 20), patch[:, ::-1, ::-1], mode="valid", axes=(1, 2)
    )
    var = uniform_filter(b * b, size) - uniform_filter(b, size) ** 2
    norm = np.sqrt(
        (patch**2).sum((1, 2))[:, None, None] * size**2 * windows(var, 20).clip(1.0e-12)
    )
    cc = dot / norm.clip(1.0e-12)
    i, j = np.unravel_index(cc.reshape(len(cc), -1).argmax(1), (41, 41))
    p = np.arange(len(i))
    peak = cc[p, i, j]

    def offset(di, dj):
        u = cc[p, (i - di).clip(0, 40), (j - dj).clip(0, 40)]
        v = cc[p, (i + di).clip(0, 40), (j + dj).clip(0, 40)]
        return (0.5 * (v - u) / (2 * peak - u - v).clip(1.0e-10)).clip(-0.5, 0.5)

    valid = (peak > 0.35) & (i > 0) & (i < 40) & (j > 0) & (j < 40)
    return np.stack([j - 20 + offset(0, 1), i - 20 + offset(1, 0)], 1), valid, peak


def prepare(root):
    for p in PUMPS:
        for start in TEST + TRAIN:
            file = root / f"split75_{p}_{start}.npz"
            if file.exists():
                continue
            im = acquire(root, p, start in TEST, start)[0].astype(float)
            im -= gaussian_filter(im, (0, 3, 3))
            out = {}
            for size in SIZES:
                rows = [
                    displacement(im[i], im[i + 1], size)
                    for k in range(0, 64, 8)
                    for i in [k, k + 2]
                ]
                d, ok, cc = [
                    np.stack(v).reshape((8, 2, 49) + v[0].shape[1:]) for v in zip(*rows)
                ]
                y = d * (SCALE / DT)
                y[..., 1] += 0.011 * y[..., 0]
                out[f"v{size}"] = y
                out[f"ok{size}"] = ok
                out[f"cc{size}"] = cc
                if size == 41:
                    old = np.load(root / f"ensemble{p}_{start}.npz")
                    np.testing.assert_array_equal(ok, old["ok"][::2, ::2])
                    np.testing.assert_allclose(y, old["vel"][::2, ::2], atol=1.0e-6)
            np.savez(file, **out)
            print(
                p, start, [int(out[f"ok{s}"].all(1).sum()) for s in SIZES], flush=True
            )


from scipy.spatial.distance import cdist
from registered_flow import positions

AP = ["Center", "Patch", "Smooth"]


def spatial(u):
    # Each feature uses only the same four frames. Smooth operates across sites.
    if u.shape != (8, 49, 9, 2, 4):
        raise ValueError("unexpected patch support")
    a = u.reshape(-1, 9, 2, 4)
    point = features(np.repeat(a[:, 4:5], 9, 1)).reshape(8, 49, -1)
    patch = features(a).reshape(8, 49, -1)
    h = np.exp(-0.5 * (cdist(positions(), positions()) / 2.0) ** 2)
    return dict(Center=point, Patch=patch, Smooth=(h / h.sum(1, keepdims=True)) @ patch)


def load_window(root, p, k):
    a = np.load(root / f"split75_{p}_{k}.npz")
    u = np.load(root / f"ensemble{p}_{k}.npz")["u"]
    v = {n: a[f"v{n}"] for n in SIZES}
    ok = {n: a[f"ok{n}"].all(1) for n in SIZES}
    return spatial(np.stack(np.split(u, 8, axis=-1))[..., :4]), v, ok


def center(x, mask):
    return (x - (x * mask[..., None]).sum(0) / mask.sum(0).clip(1)[:, None])[mask]


def select(win, n, common):
    ok = win[2]
    mask = np.logical_and.reduce(list(ok.values())) if common else ok[n]
    return mask & (mask.sum(0) >= 3)


def fit(source, n, ap, strict=False):
    # Estimate a linear map on within-site contrasts, pooled over training windows.
    x = []
    y = []
    for win in source:
        mask = select(win, n, strict)
        x.append(center(win[0][ap], mask))
        y.append(center(win[1][n].mean(1), mask))
    x = np.concatenate(x)
    y = np.concatenate(y)
    scale = x.std(0).clip(0.01)
    x = x / scale
    beta = np.linalg.solve(
        x.T @ x / len(x) + 0.25 * np.eye(x.shape[1]), x.T @ y / len(x)
    )
    return beta / scale[:, None]


def assess(win, n, ap, beta, common):
    mask = select(win, n, common)
    a, b = [center(win[1][n][:, j], mask) for j in range(2)]
    y = (a + b) / 2
    pred = win[0][ap] @ beta
    f = np.stack([center(np.roll(pred, -k, axis=0), mask) for k in range(8)])
    skill = ((2 * y - f) * f).sum((1, 2))
    return dict(
        n=len(y),
        sites=int(mask.any(0).sum()),
        observed=float((y * y).sum()),
        noise=float(((a - b) ** 2).sum() / 4),
        shared=float((a * b).sum()),
        skill=skill.tolist(),
        cross=float((f[0] * y).sum()),
        pred=float((f[0] ** 2).sum()),
    )


def aggregate(rows):
    v = lambda k: sum(r[k] for r in rows)
    d = np.zeros(1)
    for r in rows:
        d = (d[:, None] + np.array(r["skill"])[None, :]).ravel()
    t = v("observed")
    s = v("shared")
    p = v("pred")
    num = v("n")
    if t < 1.0e-10 or num == 0:
        return dict(n=num)

    def ratio(a, b):
        return float(a / b) if b > 1e-10 else None

    return dict(
        n=num,
        sites=v("sites"),
        reliable=s / t,
        shared_rho25=(t - v("noise") * 1.25 / 0.75) / t,
        rmse=np.sqrt((t - d[0]) / num),
        null=np.sqrt(t / num),
        noise_rms=np.sqrt(v("noise") / num),
        fraction=ratio(d[0], s),
        raw=d[0] / t,
        aligned=d[0] / t - d.mean() / t,
        rank=float((d >= d[0] - 1e-9).mean()),
        count=len(d),
        corr=ratio(v("cross"), np.sqrt(t * p)),
    )


def run(root):
    prepare(root)
    data = {(p, k): load_window(root, p, k) for p in PUMPS for k in TRAIN + TEST}
    result = []
    for common, strict in [(False, False), (True, False), (True, True)]:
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
                                **assess(data[p, k], n, ap, beta, common),
                            )
                        )
                summary = aggregate(rows)
                per = {p: aggregate([r for r in rows if r["pump"] == p]) for p in PUMPS}
                result.append(
                    dict(
                        common=common,
                        strict_train=strict,
                        size=n,
                        width=SCALE * n,
                        ap=ap,
                        folds=rows,
                        summary=summary,
                        pumps=per,
                    )
                )
                print(
                    common,
                    n,
                    ap,
                    {
                        k: round(float(u), 4) if u is not None else None
                        for k, u in summary.items()
                    },
                    flush=True,
                )
    (iq.OUT / "optical_resolution.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(result):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (ap, c) in enumerate(zip(AP, ["#657a99", "#b97a4e", "#007964"])):
        for b, strict, title in zip(
            ax[1:],
            [False, True],
            ["Skill (%) · common test", "Skill (%) · common train and test"],
        ):
            s = [
                r["summary"]["fraction"]
                for r in result
                if r["ap"] == ap and r["common"] and r["strict_train"] == strict
            ]
            b.bar(
                np.arange(3) + 0.23 * (j - 1),
                [100 * v if v is not None else np.nan for v in s],
                0.22,
                label=ap,
                color=c,
            )
            b.set(title=title)
    for j, (key, label, c) in enumerate(
        [
            ("reliable", "Independent errors", "#363a56"),
            ("shared_rho25", "Correlation 0.25", "#9a8fbc"),
        ]
    ):
        s = [
            r["summary"][key]
            for r in result
            if r["ap"] == "Patch" and r["common"] and not r["strict_train"]
        ]
        ax[0].bar(
            np.arange(3) + 0.33 * (j - 0.5),
            100 * np.array(s),
            0.32,
            color=c,
            label=label,
        )
    ax[0].set(title="Shared optical energy (%)")
    for b in ax:
        b.axhline(0, color="#30343e", lw=0.8)
        b.set(
            xticks=range(3),
            xticklabels=[f"{n*SCALE:.2f}" for n in SIZES],
            xlabel="Optical width (mm)",
        )
        b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *[sum([b.get_legend_handles_labels()[j] for b in ax[:2]], []) for j in [0, 1]],
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(iq.OUT / "optical_resolution.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
