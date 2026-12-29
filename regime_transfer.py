"""Four-echo velocity adaptation with a separate within-file reference packet."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import torch
from local_confidence import (
    HOLDOUT,
    source,
    combine,
    PUMPS,
    apply,
    descriptors,
    train,
    law,
    waterloo,
    project,
    limits,
    score,
    iq,
)
from water_vectors import maps


def boundary(power, coords, fraction=0.65):
    # Axial/lateral pixel sizes in mm. Keep all bright flow components.
    z, x = coords[:, 0, 2] * 1000, coords[0, :, 0] * 1000
    dz, dx = np.diff(z).mean(), np.diff(x).mean()
    sm = gaussian_filter(power, (0.28 / dz, 0.55 / dx))
    low, high = np.percentile(sm, [15, 98])
    mask = sm > low + fraction * (high - low)
    d = distance_transform_edt(mask, sampling=(dz, dx))
    return mask, RegularGridInterpolator((z, x), d)


def sites(root, key, i, fraction=0.65):
    # Same evaluation sites as probe_velocity.waterloo.
    z, x = np.mgrid[1:24, 1:24]
    grid = (25 * z + x).ravel()
    v, p = maps(root, key)
    g = grid[p[i, grid] >= np.quantile(p[i, grid], 0.85)]
    co = np.load(root / (key + "coords.npy"))
    power = np.load(root / (key + "power_doppler.npy"))[i]
    mask, dist = boundary(power, co, fraction)
    return g, dist(np.stack([6 + (g // 25) * 20 / 24, g % 25 - 12], 1)), v[0, g] * 1000


def preview(root):
    fig, ax = plt.subplots(2, 2, figsize=(10, 5), layout="constrained")
    for a, key in zip(ax.ravel(), HOLDOUT):
        c = np.load(root / (key + "coords.npy"))
        p = np.load(root / (key + "power_doppler.npy"))[1]
        mask, _ = boundary(p, c)
        z, x = c[:, 0, 2] * 1000, c[0, :, 0] * 1000
        a.pcolormesh(x, z, p, cmap="gray", shading="auto")
        a.contour(x, z, mask, levels=[0.5], colors="#36ebd0")
        g, d, _ = sites(root, key, 1)
        a.scatter(
            g % 25 - 12,
            6 + (g // 25) * 20 / 24,
            c=np.where(d <= 1, "#e47827", "#236db5"),
            s=9,
        )
        a.invert_yaxis()
        a.set(title=key, xlabel="Lateral (mm)", ylabel="Depth (mm)")
    fig.savefig(iq.OUT / "flow_edges.png", dpi=150)


def design(dist, F):
    # Four-echo posterior moments. Preserve direction and scale in velocity space.
    w, m, s = project(dist, F)
    a = w.exp()[..., None]
    center = (a * m).sum(1)
    spread = (a * ((m - center[:, None]).square() + s * s)).sum(1).sqrt()
    return torch.cat([center, spread], 1)


def ridge(x, y):
    # Shrink slopes in standardized units. Do not penalize the intercept.
    mu = x.mean(0)
    scale = x.std(0).clamp_min(1.0)
    a = (x - mu) / scale
    b = torch.linalg.solve(
        a.T @ a + 0.15 * len(x) * torch.eye(x.shape[1], dtype=x.dtype),
        a.T @ (y - y.mean(0)),
    )
    return lambda t: (t - mu) / scale @ b + y.mean(0)


def adapt(x, y, t):
    # Fit a two-dimensional Student law. Estimate its covariance with
    # leave-one-lateral-strip-out style folds (contiguous blocks of sorted sites).
    y = y.double()
    err = torch.empty_like(y)
    fold = torch.arange(len(x)) * 5 // len(x)
    for j in range(5):
        h = fold == j
        err[h] = y[h] - ridge(x[~h], y[~h])(x[h])
    cov = err.T @ err / len(err) + torch.eye(2, dtype=x.dtype) * 25.0
    return ridge(x, y)(t), cov


def student(pred, y):
    from scipy.stats import t

    mean, cov = pred
    nu = 5
    scale = cov * ((nu - 2) / nu)
    delta = mean - y
    d = (delta * torch.linalg.solve(scale, delta.T).T).sum(1)
    nll = (
        np.log(2 * np.pi)
        + 0.5 * torch.linalg.slogdet(scale).logabsdet
        + 0.5 * (nu + 2) * torch.log1p(d / nu)
    )
    radius = t.ppf(0.9, nu) * scale.diag().sqrt()
    return mean, radius.expand_as(mean), nll


def summarize(mean, radius, nll, y, mid=None):
    if mid is None:
        mid = mean
    return dict(
        sq=(mean - y).square().sum(1).tolist(),
        nll=nll.tolist(),
        cover=((mid - y).abs() <= radius).double().mean(1).tolist(),
        width=(2 * radius).mean(1).tolist(),
    )


def run(root):
    from local_confidence import density, calibrate

    torch.set_num_threads(1)
    fit = combine([source(root, 448, p) for p in PUMPS])
    u, v, F = fit
    sd = (apply(F, v) - descriptors(u, F)[1]).square().mean(0).sqrt()
    ref = F.double().norm(dim=2).median(0).values
    nets = [train(fit, seed, True) for seed in [5901, 5902, 5903]]

    @torch.no_grad()
    def packet(key):
        for i, (start, b) in enumerate(waterloo(root, key)):
            _, v, F = b
            dist = law(nets, "Gated", b, sd, ref)
            g, d, prev = sites(root, key, i)
            assert np.allclose(v.numpy(), maps(root, key)[0][i, g] * 1000, atol=0.001)
            yield design(dist, F), v.double(), g, d, prev, start, dist, F

    # Use one early packet per development file, matching the timing of adaptation.
    dev = [next(packet(k)) for k in ("Acq0", "Acq1")]
    common = [torch.cat([r[j] for r in dev]) for j in (0, 1)]
    factor = calibrate(
        [(limits(project(d, F)), y) for _, y, _, _, _, _, d, F in packet("Acq1")]
    )
    rows = []
    for key in HOLDOUT:
        early, *late = packet(key)
        x, y, g = early[:3]
        ix = np.argsort(g % 25, kind="stable")
        for i, (t, v, grid, depth, prev, start, dist, F) in enumerate(late, 1):
            mean, lo, hi = limits(project(dist, F))
            r = dict(
                key=key,
                start=start,
                grid=grid.tolist(),
                depth=depth.tolist(),
                speed=v.norm(dim=1).tolist(),
                persistence=((prev - v.numpy()) ** 2).sum(1).tolist(),
            )
            for f in (0.55, 0.75):
                r[str(f)] = sites(root, key, i, f)[1].tolist()
            r["Frozen"] = summarize(
                mean, (hi - lo) * factor / 2, -density(dist, F, v), v, (lo + hi) / 2
            )
            for tag, a, b, test in [
                ("Pooled", *common, t),
                ("Mean", x[ix] * 0, y[ix], t * 0),
                ("Adapted", x[ix], y[ix], t),
            ]:
                pred = adapt(a, b, test)
                r[tag] = summarize(*student(pred, v), v)
            rows.append(r)
    (iq.OUT / "regime_transfer.json").write_text(
        json.dumps(dict(rows=rows, factor=factor), allow_nan=False)
    )
    preview(root)
    plot(rows)


def summarize_rows(rows, tag, field="depth", low=0, high=1e6):
    arr = lambda k: np.concatenate([r[k] for r in rows])
    keep = (arr(field) >= low) & (arr(field) < high)

    def val(k):
        a = (
            np.concatenate([r[tag][k] for r in rows])
            if tag != "Persistence"
            else arr("persistence")
        )
        return a[keep].mean()

    return [int(keep.sum()), np.sqrt(val("sq"))] + (
        [val(k) for k in ["nll", "cover", "width"]] if tag != "Persistence" else []
    )


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(
            ["Frozen", "Pooled", "Mean", "Adapted", "Persistence"],
            ["#7c8eaa", "#92538f", "#d18a36", "#00806e", "#445061"],
        )
    ):
        for a, bins, key, title in [
            (ax[0], [0, 1.000001, 1e6], "depth", "Flow boundary proxy"),
            (ax[1], [0, 300, 600, 1e6], "speed", "Reference speed (mm/s)"),
        ]:
            values = [
                summarize_rows(rows, tag, key, l, h)[1] for l, h in zip(bins, bins[1:])
            ]
            a.bar(
                np.arange(len(values)) + 0.17 * (j - 2),
                values,
                0.16,
                color=c,
                label=tag,
            )
            a.set(
                title=title,
                xticks=range(len(values)),
                xticklabels=(
                    ["≤1 mm", ">1 mm"]
                    if key == "depth"
                    else ["<300", "300–599", "≥600"]
                ),
                ylabel="RMSE (mm/s)",
            )
        if tag != "Persistence":
            vals = [
                summarize_rows([r for r in rows if r["key"] == k], tag)[3]
                for k in HOLDOUT
            ]
            ax[2].bar(np.arange(4) + 0.2 * (j - 1.5), vals, 0.19, color=c)
    ax[2].set(
        xticks=range(4), xticklabels=HOLDOUT, title="Marginal 80% coverage", ylim=(0, 1)
    )
    ax[2].axhline(0.8, color=".3", ls="--")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(iq.OUT / "regime_transfer.png", dpi=155)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
