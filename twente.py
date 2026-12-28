"""Frozen four-echo replay on Twente vortex flow. Data attribution in README."""

import sys, json
from pathlib import Path
import numpy as np

PUMPS = [80, 120, 160]


def reader(folder, pump):
    from external_iq import SIZES, RangeReader

    SIZES.update(dict(zip(PUMPS, [1438580736, 1503854592, 1505165312])))
    r = RangeReader(folder / f"twente{pump}", pump)
    r.url = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/twente-vortexflow/data/AcqData_PVoltage{pump}_TVoltage3.4.hdf5"
    return r


from scipy.signal import hilbert, fftconvolve
from scipy.ndimage import gaussian_filter, uniform_filter
import matplotlib.pyplot as plt
import hierarchical_iq as hi

RADIUS = 0.0568
BETA = np.deg2rad([-10.0, 10.0])
TAGS = ["Lag", "Shared", "Learned"]
N = 40


def grid():
    z, theta = np.meshgrid(
        np.linspace(0.066, 0.086, 25), np.linspace(-0.075, 0.075, 25), indexing="ij"
    )
    return z.ravel(), theta.ravel()


def steering(fc, c, dt):
    return -2 * np.pi * fc * dt / c * np.stack([np.sin(BETA), 1 + np.cos(BETA)], -1)


def beamform(raw, e, fs, c):
    # Local radial transmit, symmetric receive sectors relative to each ray.
    depth, th = grid()
    x = (RADIUS + depth) * np.sin(th)
    z = (RADIUS + depth) * np.cos(th) - RADIUS
    dx = x[:, None] - e[:, 0]
    dz = z[:, None] - e[:, 2]
    t = (depth[:, None] + np.hypot(dx, dz)) * fs / c
    j = np.floor(t).astype(int)
    assert j.min() >= 0 and j.max() + 1 < raw.shape[1]
    out = []
    rf = hilbert(raw, axis=1)
    for beta in BETA:
        delta = np.arctan2(dx, dz) - th[:, None] - beta
        w = 0.5 + 0.5 * np.cos(np.pi * np.clip(delta / 0.095, -1, 1))
        assert np.all(w.sum(1) > 0)
        w /= w.sum(1, keepdims=True)
        iq = sum(
            np.einsum("tpc,pc->pt", rf[:, j + r, np.arange(len(e))], w * a)
            for r, a in [(0, 1 - t + j), (1, t - j)]
        )
        out.append(iq)
    return np.stack(out, axis=1).astype(complex)


def load(folder, pump):
    import h5py

    r = reader(folder, pump)
    with h5py.File(r, "r") as f:
        assert np.array_equal(f["track_schedule"][:], np.tile([0, 1], 750))
        t = f["tracks/track_0"]
        assert t["label"][()] == b"short imaging pulse"
        for i in [0, 1]:
            assert np.allclose(
                f[f"tracks/track_{i}/scan/time_to_next_transmit"][:], 0.002
            )
        dt = 0.004
        s = t["scan"]
        fs, c, fc = [
            float(s[k][()])
            for k in ["sampling_frequency", "sound_speed", "center_frequency"]
        ]
        assert s["initial_times"][0] == 0
        chunks = []
        for name in ["raw_data", "image/values"]:
            d = t["data/" + name]
            a, b = [
                d.id.get_chunk_info_by_coord((i,) + (0,) * (d.ndim - 1))
                for i in [0, N - 1]
            ]
            r.warm(a.byte_offset, b.byte_offset + b.size)
            chunks.append(d[:N])
        iq = beamform(chunks[0][:, 0, :, :, 0], f["probe/probe_geometry"][:], fs, c)
        # Reorient as in the dataset's reference_mapping.png.
        return iq, steering(fc, c, dt), chunks[1].transpose(0, 2, 1)[:, ::-1, ::-1], dt


def displacement(a, b):
    # Normalized template matching. 41-pixel template, 20-pixel search.
    y, x = np.meshgrid(np.arange(135, 346, 35), np.arange(225, 436, 35), indexing="ij")

    def windows(u, n):
        return np.lib.stride_tricks.sliding_window_view(u, (2 * n + 1, 2 * n + 1))[
            y.ravel() - n, x.ravel() - n
        ]

    patch = windows(a, 20).copy()
    patch -= patch.mean((1, 2), keepdims=True)
    dot = fftconvolve(windows(b, 40), patch[:, ::-1, ::-1], mode="valid", axes=(1, 2))
    var = uniform_filter(b * b, 41) - uniform_filter(b, 41) ** 2
    norm = np.sqrt(
        (patch**2).sum((1, 2))[:, None, None] * 41**2 * windows(var, 20).clip(1.0e-12)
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


def optical(images, dt, threshold=0.35):
    z = images.astype(float)
    z -= gaussian_filter(z, (0, 3, 3))
    rows = [displacement(a, b) for a, b in zip(z[:-1], z[1:])]
    d, ok, cc = [np.stack(u) for u in zip(*rows)]
    if threshold != 0.35:
        ok = (cc > threshold) & (np.abs(d) < 19.5).all(-1)
    assert ok.any()
    # Chamber gap ~30 mm across ~340 px. A scale estimate, not a calibration.
    return dict(
        v=np.median(d[ok], axis=0) * (0.030 / 340) / dt,
        valid=int(ok.sum()),
        n=ok.size,
        peak=float(np.median(cc)),
    )


def rotate(v):
    theta = grid()[1][hi.CENTER]
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([v[:, 0] * c + v[:, 1] * s, v[:, 1] * c - v[:, 0] * s], 1)


def frozen():
    assert not hi.COARSE
    train = json.loads((hi.OUT / "hierarchical_iq.json").read_text())["single"][
        "training"
    ]
    prior = np.mean([train[k] for k in hi.KEYS], axis=0)
    assert prior.shape == (7, 91) and np.isclose(prior.sum(), 1)
    return prior


def estimates(x, G, bank, prior):
    est, _ = hi.infer(x, bank, prior)
    lag = np.angle((x[:, :, 1:] * x[:, :, :-1].conj()).sum(-1))
    v = {"Lag": lag[hi.CENTER] @ np.linalg.inv(G).T}
    for k in TAGS[1:]:
        v[k] = est[k][0]
    return {k: np.median(rotate(u), axis=0).tolist() for k, u in v.items()}, est[
        "Learned"
    ][1]


def run(folder):
    prior = frozen()
    rows = []
    for pump in PUMPS:
        y, G, im, dt = load(folder, pump)
        bank = hi.kernels(G)
        for j in range(0, N, 5):
            v, pred = estimates(y[:, :, j : j + 4], G, bank, prior)
            ref = optical(im[j : j + 4], dt)
            for level in (0.25, 0.45):
                alt = optical(im[j : j + 4], dt, level)
                ref[str(level)] = dict(v=alt["v"].tolist(), valid=alt["valid"])
            v["Camera"] = ref.pop("v").tolist()
            target = y[hi.CENTER, :, j + 4]
            ratio = np.linalg.norm(pred - target) / np.linalg.norm(
                y[hi.CENTER, :, j + 3] - target
            )
            rows.append(dict(pump=pump, frame=j, v=v, ratio=float(ratio), **ref))
        print(pump, flush=True)
    save(rows, G, prior)


def save(rows, G, prior):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.55), layout="constrained")
    summary = {}
    for p in PUMPS:
        r = [v for v in rows if v["pump"] == p]
        s = {k: float(np.mean([v["v"][k][0] for v in r])) for k in TAGS + ["Camera"]}
        s["forecast"] = float(np.mean([v["ratio"] for v in r]))
        s["valid"] = sum(v["valid"] for v in r) / sum(v["n"] for v in r)
        for k in TAGS:
            s[k + "_mae"] = float(
                np.mean([abs(v["v"][k][0] - v["v"]["Camera"][0]) for v in r])
            )
        summary[p] = s
    print(summary)
    for k, c in zip(["Camera"] + TAGS, ["#1b334d", "#b98244", "#937195", "#068879"]):
        ax[0].plot(
            PUMPS, [s[k] for s in summary.values()], marker="o", color=c, label=k
        )
        if k != "Camera":
            ax[1].plot(
                PUMPS, [s[k + "_mae"] for s in summary.values()], marker="o", color=c
            )
    for p, s in summary.items():
        ax[2].scatter(
            [p] * 8,
            [v["ratio"] for v in rows if v["pump"] == p],
            color="#068879",
            s=16,
            alpha=0.6,
        )
        ax[2].plot([p - 9, p + 9], [s["forecast"]] * 2, color="#1b334d", lw=3)
    ax[2].axhline(1, ls="--", color="grey")
    for a, title, unit in zip(
        ax,
        ["A   Lateral velocity", "B   Gap to camera", "C   Fifth short pulse"],
        [
            "Regional median (m/s)",
            "Mean absolute gap (m/s)",
            "Error relative to persistence",
        ],
    ):
        a.set(xticks=PUMPS, xlabel="Pump voltage (V)", ylabel=unit)
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(hi.OUT / "twente.png", dpi=165)
    (hi.OUT / "twente.json").write_text(
        json.dumps(
            dict(summary=summary, rows=rows, steering=G.tolist(), prior=prior.tolist()),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
