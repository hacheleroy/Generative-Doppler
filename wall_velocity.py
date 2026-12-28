"""Prescribed velocity fields in measured backgrounds and a phase-free disk reference."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter, binary_erosion
from scipy.optimize import minimize_scalar
import matplotlib.pyplot as plt
from local_mix import OUT, SEEDS, learn, read, patches, fit_gate, separate
from short_transfer import tubes
from experimental import disk, corr
from resolve import NYQ


def fit_rotation(envelope, dt=1e-4):
    # Input is magnitude only. Pixel units, positive rotation from x toward depth.
    z, x = np.mgrid[:101, :101]
    keep = (x - 47) ** 2 + (z - 41) ** 2 < 27**2
    z, x = z[keep], x[keep]
    cx, cz = 47, 41

    def objective(omega):
        t = (envelope.shape[-1] - 4) * dt * omega
        u = cx + (x - cx) * np.cos(t) - (z - cz) * np.sin(t)
        v = cz + (x - cx) * np.sin(t) + (z - cz) * np.cos(t)
        return -np.mean(
            [
                np.corrcoef(
                    map_coordinates(envelope[:, :, j - 4], [v, u], order=3),
                    envelope[:, :, j][keep],
                )[0, 1]
                for j in range(4)
            ]
        )

    grid = np.arange(-100, 101, 10)
    best = grid[np.argmin([objective(w) for w in grid])]
    omega = minimize_scalar(
        objective, bounds=(best - 10, best + 10), method="bounded"
    ).x
    return np.array([cx, cz, omega])


def velocity(y, nyq):
    return nyq * np.angle(corr(y)) / np.pi


def estimate(x, nets, gate, nyq):
    d = x - x.mean(-1, keepdims=True)
    z, _ = separate(nets, gate, x)
    result = {k: velocity(u, nyq) for k, u in z.items() if k != "Half"}
    result["Raw"] = velocity(x[:, 4], nyq)
    result["Mean"] = velocity(d[:, 4], nyq)
    result["Pool"] = (
        nyq * np.angle((d[:, :, 1:] * d[:, :, :-1].conj()).sum((1, 2))) / np.pi
    )
    return result, z


def metrics(v, truth, m):
    delta = v[m] - truth[m]
    return dict(
        rmse=float(np.sqrt(np.mean(delta**2))),
        bias_abs_speed=float(np.mean(abs(v[m]) - abs(truth[m]))),
    )


def disk_test(iq, nyq, nets, gate):
    fits = [
        fit_rotation(abs(iq[:, :, s:stop]))
        for s, stop in [(16, 32), (16, 24), (24, 32)]
    ]
    cx, cz, omega = fits[0]
    z, x = np.mgrid[0:101, 0:101]
    radius = 0.3 * np.hypot(z - cz, x - cx)
    ref = -omega * (x - cx) * 0.0003
    rows = []
    for i in range(0, 16, 4):
        for name, mask in [
            ("Core", radius < 8),
            ("Rim", (radius >= 8) & (radius < 10)),
        ]:
            packet = patches(iq[:, :, i : i + 4], mask)
            v, _ = estimate(packet, nets, gate, nyq)
            rows.append(
                dict(
                    start=i,
                    region=name,
                    n=len(packet),
                    metrics={
                        k: metrics(u, ref[mask], slice(None)) for k, u in v.items()
                    },
                )
            )
    return dict(fits=[a.tolist() for a in fits], rows=rows)


def inject(mask, kind, g):
    # Across-tube coordinate from the principal axis of the supplied segmentation.
    z, x = np.indices(mask.shape)
    points = np.stack([z, x], -1)
    center = points[mask].mean(0)
    axis = np.linalg.eigh(np.cov(points[mask].T))[1][:, 0]
    if axis[0] < 0:
        axis = -axis
    dist = (points - center) @ axis
    r = dist / (abs(dist[mask]).max() + 0.5)
    if kind.startswith("Local"):
        # Put the two walls halfway outside the segmented column.
        height = mask.sum(0).clip(1)
        mid = (mask * z).sum(0) / height
        r = (z - mid) * 2 / height
    v = mask * 0.32 * (1 - r * r)
    if kind.endswith("Reversal"):
        v *= np.tanh(6 * r)
    # A spatially correlated speckle field rotates at the prescribed velocity.
    a = gaussian_filter(g.normal(size=v.shape) + 1j * g.normal(size=v.shape), 0.65)
    a /= np.sqrt(np.mean(abs(a[mask]) ** 2))
    clean = (
        mask[..., None]
        * a[..., None]
        * np.exp(1j * np.pi * v[..., None] * np.arange(4) / NYQ)
    )
    blurred = gaussian_filter(clean, (0.6, 0.6, 0))
    return v, blurred


def wall_test(data, nets, gate):
    rows = []
    for k, bg, m, *_ in data:
        inner = binary_erosion(m, np.ones((3, 3)))
        keep = m & (np.arange(m.shape[1]) >= 53)
        keep[:, -1] = False
        where = np.where(keep)
        assert np.all(
            (where[0] > 0) & (where[0] < m.shape[0] - 1) & (where[1] < m.shape[1] - 1)
        )
        for kind in ["Parabolic", "Reversal", "LocalParabolic", "LocalReversal"]:
            for seed in range(12):
                j = 80 + 4 * seed
                t = bg[:, :, j : j + 4]
                true, b = inject(m, kind, np.random.default_rng(814 + seed))
                for db in (-20, -10):
                    u = b * np.sqrt(
                        10 ** (db / 10)
                        * np.mean(abs(t[keep]) ** 2)
                        / np.mean(abs(b[keep]) ** 2)
                    )
                    y = u[keep]
                    v, z = estimate(patches(t + u, keep), nets, gate, NYQ)
                    v["Clean"] = velocity(y, NYQ)
                    v["Zero"] = np.zeros(len(y))
                    for region, sel in [("Edge", ~inner[keep]), ("Inner", inner[keep])]:
                        assert sel.any()
                        stats = {
                            tag: metrics(val, true[keep], sel) for tag, val in v.items()
                        }
                        nmse = {
                            tag: float(
                                np.sum(abs(val[sel] - y[sel]) ** 2)
                                / np.sum(abs(y[sel]) ** 2)
                            )
                            for tag, val in z.items()
                            if tag != "Half"
                        }
                        rows.append(
                            dict(
                                tube=k,
                                profile=kind,
                                seed=seed,
                                db=db,
                                region=region,
                                n=int(sel.sum()),
                                rmse={t: d["rmse"] for t, d in stats.items()},
                                nmse=nmse,
                            )
                        )
    return rows


def average(rows, field):
    return {k: float(np.mean([r[field][k] for r in rows])) for k in rows[0][field]}


def run(folder):
    train, _ = read(folder)
    nets = [learn(train, i) for i in SEEDS]
    gate = fit_gate(train, nets)
    rows = wall_test(tubes(folder, 0), nets, gate)
    result = dict(
        injections=rows, disk=disk_test(*disk(folder / "disk.mat"), nets, gate)
    )
    result["groups"] = {}
    for prof in ["Parabolic", "Reversal", "LocalParabolic", "LocalReversal"]:
        for region in ["Edge", "Inner"]:
            group = [r for r in rows if r["profile"] == prof and r["region"] == region]
            result["groups"][prof + region] = {
                k: average(group, k) for k in ["rmse", "nmse"]
            }
    print(result["groups"], result["disk"]["fits"], flush=True)
    (OUT / "wall_velocity.json").write_text(
        json.dumps(result, allow_nan=False, indent=1)
    )
    plot(result)


def plot(r):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    tags = ["Raw", "Mean", "Pixel", "Patch", "Adaptive", "Pool", "Clean", "Zero"]
    colors = [
        "#8297aa",
        "#45536b",
        "#cf7831",
        "#008375",
        "#8267a3",
        "#a74865",
        "#6e952c",
        "#aaa",
    ]
    for i, (tag, c) in enumerate(zip(tags, colors)):
        for a, p in zip(ax[:2], ["LocalParabolic", "LocalReversal"]):
            a.bar(
                np.arange(2) + 0.103 * (i - 3.5),
                [r["groups"][p + k]["rmse"][tag] for k in ["Inner", "Edge"]],
                0.1,
                color=c,
                label=tag,
            )
        if i < 6:
            ax[2].bar(
                np.arange(2) + 0.12 * (i - 2.5),
                [
                    np.mean(
                        [
                            z["metrics"][tag]["rmse"]
                            for z in r["disk"]["rows"]
                            if z["region"] == k
                        ]
                    )
                    for k in ["Core", "Rim"]
                ],
                0.115,
                color=c,
            )
    for i, (a, title) in enumerate(
        zip(
            ax,
            ["A   Parabolic injection", "B   Reversing injection", "C   Rotating disk"],
        )
    ):
        a.set(
            xticks=[0, 1],
            xticklabels=["Interior", "Edge"] if i < 2 else ["Core", "Rim"],
            ylabel="Axial RMSE (m/s)",
        )
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["right", "top"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=8,
        frameon=False,
        fontsize=9
    )
    fig.savefig(OUT / "wall_velocity.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
