"""Camera-supervised vector distributions on Twente short-pulse RF."""

import json, sys
from pathlib import Path
import numpy as np
from twente import reader, PUMPS, RADIUS, BETA, steering, displacement, hi
from scipy.signal import hilbert
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt

DT = 0.004
N = 64
HIGH = {80: 1547829248, 120: 1540554752, 160: 1553006592}


def acquire(folder, pump, high, start=0):
    import h5py
    from external_iq import SIZES, RangeReader

    if high:
        key = f"high{pump}"
        SIZES[key] = HIGH[pump]
        r = RangeReader(folder / key, key)
        r.url = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/twente-vortexflow/data/AcqData_PVoltage{pump}_TVoltage7.1.hdf5"
    else:
        r = reader(folder, pump)
    with h5py.File(r, "r") as f:
        assert np.array_equal(f["track_schedule"][:], np.tile([0, 1], 750))
        for i in [0, 1]:
            assert np.allclose(
                f[f"tracks/track_{i}/scan/time_to_next_transmit"][:], DT / 2
            )
        t = f["tracks/track_0"]
        assert t["label"][()] == b"short imaging pulse"
        s = t["scan"]
        fs, c, fc = [
            float(s[k][()])
            for k in ["sampling_frequency", "sound_speed", "center_frequency"]
        ]
        chunks = []
        for name in ["image/values", "raw_data"]:
            d = t["data/" + name]
            a, b = [
                d.id.get_chunk_info_by_coord((i,) + (0,) * (d.ndim - 1))
                for i in [start, start + N - 1]
            ]
            r.warm(a.byte_offset, b.byte_offset + b.size)
            chunks.append(d[start : start + N])
        return (
            chunks[0].transpose(0, 2, 1)[:, ::-1, ::-1],
            chunks[1][:, 0, :, :, 0],
            f["probe/probe_geometry"][:],
            fs,
            c,
            fc,
        )


from scipy.special import logsumexp, ndtr
import torch
from torch import nn

SCALE = 30 / 338
TOP = 59.8
BOTTOM = 92.08
CYL = np.array([-46.6, 74.6])
CYL = CYL + 3 * (CYL + [0, 56.8]) / np.linalg.norm(CYL + [0, 56.8])


def register(x, y):
    # Wall lines and cylinder from 80 V / 3.4 V only. Coordinates in mm.
    top = 75.0 - 0.021 * x
    bottom = 405.0 + 0.002 * x
    return CYL[0] + SCALE * (x - 114), TOP + (BOTTOM - TOP) * (y - top) / (bottom - top)


def positions():
    y, x = np.meshgrid(np.arange(135, 346, 35), np.arange(225, 436, 35), indexing="ij")
    return np.stack(register(x.ravel(), y.ravel()), 1)


def beams(raw, e, fs, c, offset):
    centers = positions() + [offset, 0]
    dz, dx = np.mgrid[-1:2, -1:2]
    x, z = (centers[:, None] + 0.75 * np.stack([dx.ravel(), dz.ravel()], 1)).reshape(
        -1, 2
    ).T * 0.001
    th = np.arctan2(x, z + RADIUS)
    a = x[:, None] - e[:, 0]
    b = z[:, None] - e[:, 2]
    t = ((np.hypot(x, z + RADIUS) - RADIUS)[:, None] + np.hypot(a, b)) * fs / c
    i = t.astype(int)
    assert i.min() >= 0 and i.max() + 1 < raw.shape[1]
    result = []
    for beta in BETA:
        delta = np.arctan2(a, b) - th[:, None] - beta
        w = 0.5 + 0.5 * np.cos(np.pi * np.clip(delta / 0.095, -1, 1))
        assert np.all(w.sum(1) > 0)
        w /= w.sum(1, keepdims=True)
        iq = sum(
            np.einsum("tpc,pc->pt", raw[:, i + r, np.arange(len(e))], w * q)
            for r, q in [(0, 1 - t + i), (1, t - i)]
        )
        result.append(iq.reshape(49, 9, -1))
    return np.stack(result, 2), th[4::9]


def features(u, theta, G):
    # Per-view, lag-specific sample correlations in a 3x3 patch.
    x = u.reshape(49, 9, 2, -1, 4).transpose(3, 0, 2, 1, 4)
    cross = []
    for k in (1, 2, 3):
        a, b = x[..., k:], x[..., :-k]
        q = (a * b.conj()).sum((-2, -1)) / np.sqrt(
            (abs(a) ** 2).sum((-2, -1)) * (abs(b) ** 2).sum((-2, -1))
        ).clip(1e-14)
        cross.extend([q.real, q.imag, abs(q)])
    v = np.angle(cross[0] + 1j * cross[1]) @ np.linalg.inv(G).T
    c, s = np.cos(theta), np.sin(theta)
    vel = np.stack([c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0]], -1)
    f = np.concatenate(cross + [vel], -1)
    return (
        np.concatenate([f, np.broadcast_to(f.mean(1, keepdims=True), f.shape)], -1),
        vel,
    )


def labels(cam):
    # Aggregate the three optical increments, without reading a fifth frame.
    clean = cam.astype(float) - gaussian_filter(cam.astype(float), (0, 3, 3))
    rows = []
    for a in clean.reshape(-1, 4, *cam.shape[1:]):
        d, ok, _ = [
            np.stack(b) for b in zip(*(displacement(u, v) for u, v in zip(a, a[1:])))
        ]
        v = d * SCALE * 0.001 / DT
        v[..., 1] += 0.011 * v[..., 0]
        rows.append(
            ((v * ok[..., None]).sum(0) / ok.sum(0).clip(1)[:, None], ok.sum(0))
        )
    return tuple(np.stack(a) for a in zip(*rows))


def prepare(folder, pump, high, start=0):
    im, raw, e, fs, c, fc = acquire(folder, pump, high, start)
    raw = hilbert(raw, axis=1)
    y, n = labels(im)
    obj = dict(y=y, n=n)
    for offset in [0, 29, -2, 2]:
        iq, th = beams(raw, e, fs, c, offset)
        obj[str(offset)], lag = features(iq, th, steering(fc, c, DT))
        if not offset:
            obj["lag"] = lag
    np.savez(
        folder / (f"reg{pump}_{int(high)}.npz" if not start else f"late{pump}.npz"),
        **obj,
    )
    print(pump, high, n.shape, (n > 0).sum(), flush=True)


def train(x, y, seed):
    torch.manual_seed(seed)
    mean = x.mean(0)
    scale = x.std(0).clip(0.01)
    X = torch.tensor((x - mean) / scale, dtype=torch.float)
    Y = torch.tensor(y * 20, dtype=torch.float)
    net = nn.Sequential(
        nn.Linear(X.shape[1], 32),
        nn.SiLU(),
        nn.Linear(32, 32),
        nn.SiLU(),
        nn.Linear(32, 15),
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.004)

    def params(X):
        a = net(X).reshape(-1, 3, 5)
        return (
            a[:, :, 0].log_softmax(1),
            a[:, :, 1:3],
            0.08 + nn.functional.softplus(a[:, :, 3:]),
        )

    for _ in range(300):
        i = torch.randint(len(X), (128,))
        logw, m, s = params(X[i])
        loss = (
            -(logw - (s.log() + 0.5 * ((Y[i, None] - m) / s).square()).sum(-1))
            .logsumexp(1)
            .mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    def apply(x):
        with torch.no_grad():
            w, m, s = params(torch.tensor((x - mean) / scale, dtype=torch.float))
            return w.exp().numpy().astype(float), m.numpy() / 20, s.numpy() / 20

    return apply


def forecasts(models, x):
    w, m, s = [np.concatenate(v, 1) for v in zip(*(f(x) for f in models))]
    return w / w.sum(1, keepdims=True), m, s


def metric(y, mean):
    return dict(
        rmse=float(np.sqrt(((y - mean) ** 2).sum(1).mean())),
        bias=(mean - y).mean(0).tolist(),
        velocity=mean.mean(0).tolist(),
    )


def score(y, w, m, s):
    z = (y[:, None] - m) / s
    pit = (w[..., None] * ndtr(z)).sum(1)
    lp = logsumexp(
        np.log(w.clip(1e-30)) - (np.log(s * np.sqrt(2 * np.pi)) + 0.5 * z**2).sum(2),
        axis=1,
    )
    return dict(
        **metric(y, (w[..., None] * m).sum(1)),
        nll=float(-lp.mean()),
        coverage=((pit >= 0.1) & (pit <= 0.9)).mean(0).tolist(),
    )


def dataset(d, offset=0):
    ok = d["n"] > 0
    return (
        np.concatenate(
            [d[str(offset)][ok], np.broadcast_to(positions(), (*ok.shape, 2))[ok]], -1
        ),
        d["y"][ok],
    )


def empirical(x, y, test):
    # Mixture over training vectors, with three equally weighted feature blocks.
    from scipy.spatial.distance import cdist

    scale = x.std(0).clip(0.01) * np.sqrt([20] * 40 + [2] * 2)
    d = cdist(test / scale, x / scale, metric="sqeuclidean")
    ids = np.argsort(d, axis=1)[:, :64]
    a = -np.take_along_axis(d, ids, axis=1) / 2
    w = np.exp(a - logsumexp(a, axis=1, keepdims=True))
    m = y[ids]
    return w, m, np.full_like(m, 0.015)


def local_error(y, u, packets):
    # Remove the mean vector of each packet from both fields, over identical support.
    def centered(q):
        a = q.copy()
        for i in np.unique(packets):
            a[packets == i] -= q[packets == i].mean(0)
        return a

    return metric(centered(y), centered(u))["rmse"]


def evaluate(y, pred, packets):
    w, m, s = pred
    u = (w[..., None] * m).sum(1)
    return dict(**score(y, w, m, s), local=local_error(y, u, packets))


def run(folder):
    torch.set_num_threads(1)
    data = {
        (p, k): dict(np.load(folder / f"reg{p}_{k}.npz")) for p in PUMPS for k in (0, 1)
    }
    summary = {}
    late = {}
    for split in ["Voltage", "UnseenPump"]:
        res = {}
        late[split] = {}
        for p in PUMPS:
            train_keys = [q for q in PUMPS if split == "Voltage" or q != p]
            x, y = [
                np.concatenate(u)
                for u in zip(*(dataset(data[q, 0]) for q in train_keys))
            ]
            d = data[p, 1]
            test, ref = dataset(d)
            ok = d["n"] > 0
            strong = d["n"][ok] >= 2
            rec = dict(
                count=len(ref),
                strong=int(strong.sum()),
                ref=ref.mean(0).tolist(),
                Lag=metric(ref, d["lag"][ok]),
                Mean=metric(ref, np.broadcast_to(y.mean(0), ref.shape)),
            )
            later = dict(np.load(folder / f"late{p}.npz"))
            xx, yy = dataset(later)
            packets = np.where(later["n"] > 0)[0]
            check = dict(
                flat=local_error(yy, np.zeros_like(yy), packets),
                n=len(yy),
                ref=yy.mean(0).tolist(),
                Lag=metric(yy, later["lag"][later["n"] > 0]),
            )
            for off, name in [
                (0, "Empirical"),
                (29, "Offset"),
                (2, "Right"),
                (-2, "Left"),
            ]:
                check[name] = evaluate(
                    yy, empirical(x, y, dataset(later, off)[0]), packets
                )
            shifted = dict(later)
            shifted["0"] = np.roll(later["0"], 8, axis=0)
            check["TimeShift"] = score(yy, *empirical(x, y, dataset(shifted)[0]))
            for key, sel in [("Location", slice(-2, None)), ("IQ", slice(None))]:
                models = [train(x[:, sel], y, seed) for seed in range(81, 84)]
                check[key] = evaluate(yy, forecasts(models, xx[:, sel]), packets)
                w, m, s = forecasts(models, test[:, sel])
                rec[key] = score(ref, w, m, s)
                rec[key]["strong"] = score(ref[strong], w[strong], m[strong], s[strong])
                if key == "IQ":
                    check["NeuralTimeShift"] = evaluate(
                        yy, forecasts(models, dataset(shifted)[0]), packets
                    )
                    check["NeuralOffset"] = evaluate(
                        yy, forecasts(models, dataset(later, 29)[0]), packets
                    )
                    check["NeuralLeft"] = evaluate(
                        yy, forecasts(models, dataset(later, -2)[0]), packets
                    )
                    check["NeuralRight"] = evaluate(
                        yy, forecasts(models, dataset(later, 2)[0]), packets
                    )
                    for r in [-2, 2, 29]:
                        rec[str(r)] = score(ref, *forecasts(models, dataset(d, r)[0]))
                    # Keep one full distribution for each valid patch and packet.
                    rec["mixture"] = dict(
                        indices=np.argwhere(ok).tolist(),
                        w=w.round(6).tolist(),
                        m=m.round(6).tolist(),
                        s=s.round(6).tolist(),
                        ref=ref.round(6).tolist(),
                    )
                    # Compact the public summary to packet means and example densities.
                    rec["packets"] = []
                    mu = (w[..., None] * m).sum(1)
                    for j in np.unique(np.where(ok)[0]):
                        ix = np.where(ok)[0] == j
                        rec["packets"].append(
                            dict(
                                packet=int(j),
                                n=int(ix.sum()),
                                ref=ref[ix].mean(0).tolist(),
                                mean=mu[ix].mean(0).tolist(),
                            )
                        )
                    rec["examples"] = {k: a[:3] for k, a in rec.pop("mixture").items()}
            res[p] = rec
            late[split][p] = check
            print(
                split,
                p,
                rec["count"],
                rec["strong"],
                [
                    round(rec[k]["rmse"], 5)
                    for k in ["Lag", "Mean", "Location", "IQ", "29"]
                ],
                rec["IQ"]["coverage"],
                flush=True,
            )
        summary[split] = res
    save(summary, late)


def save(summary, late):
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.6), layout="constrained")
    ax = axes[0]
    y, x = np.meshgrid(np.arange(135, 346, 35), np.arange(225, 436, 35), indexing="ij")
    a = ax[0]
    a.scatter(*register(x, y), color="#007868", s=12)
    a.scatter(*(positions() + [29, 0]).T, color="#999ea2", s=10, marker="x")
    a.add_patch(plt.Circle(CYL, 3, color="#223956"))
    a.set_aspect("equal", adjustable="datalim")
    for z in [TOP, BOTTOM]:
        a.axhline(z, color="#344b66")
    a.set(xlim=(-55, 15), ylim=(97, 55), xlabel="Lateral (mm)", ylabel="Depth (mm)")
    a.set_title("A   Registered sites", loc="left", weight="bold", fontsize=11)
    for a, (label, res), title in zip(
        ax[1:],
        late.items(),
        ["B   New transmit voltage", "C   New voltage and pump setting"],
    ):
        for k, c, m in zip(
            ["Location", "IQ", "Offset", "Empirical"],
            ["#75787c", "#bd782a", "#855980", "#007868"],
            ["o", "^", "+", "s"],
        ):
            a.plot(
                PUMPS,
                [res[p][k]["rmse"] * 1000 for p in PUMPS],
                marker=m,
                color=c,
                label={
                    "Offset": "Empirical, +29 mm",
                    "IQ": "Neural mixture",
                    "Empirical": "Empirical, registered",
                }.get(k, k),
            )
        a.set(xticks=PUMPS, xlabel="Pump voltage (V)", ylabel="Vector RMSE (mm/s)")
        a.set_title(title, loc="left", weight="bold", fontsize=10)
    for a, (label, res), title in zip(
        axes[1, :2],
        late.items(),
        ["D   Within packets, new voltage", "E   Within packets, new pump"],
    ):
        for k, c, m in zip(
            ["Location", "IQ", "Offset", "Empirical"],
            ["#75787c", "#bd782a", "#855980", "#007868"],
            ["o", "^", "+", "s"],
        ):
            a.plot(PUMPS, [res[p][k]["local"] * 1000 for p in PUMPS], marker=m, color=c)
        a.plot(PUMPS, [res[p]["flat"] * 1000 for p in PUMPS], ls="--", color="#333333")
        a.set(xticks=PUMPS, xlabel="Pump voltage (V)", ylabel="Centred RMSE (mm/s)")
        a.set_title(title, loc="left", weight="bold", fontsize=10)
    a = axes[1, 2]
    for k, c in [("IQ", "#bd782a"), ("Empirical", "#007868")]:
        for label, marker in [("Voltage", "^"), ("UnseenPump", "s")]:
            a.plot(
                PUMPS,
                [100 * late[label][p][k]["coverage"][0] for p in PUMPS],
                marker=marker,
                color=c,
                ls="-" if label == "Voltage" else ":",
            )
    a.axhline(80, ls="--", color="#333333")
    a.set(
        xticks=PUMPS,
        xlabel="Pump voltage (V)",
        ylabel="Lateral coverage (%)",
        ylim=(-5, 105),
    )
    a.set_title("F   Nominal 80% interval", loc="left", weight="bold", fontsize=10)
    for a in axes.ravel():
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(hi.OUT / "registered_flow.png", dpi=165)
    (hi.OUT / "registered_flow.json").write_text(
        json.dumps(
            dict(
                summary=summary,
                late=late,
                centers=positions().tolist(),
                cylinder=CYL.tolist(),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--prepare" in sys.argv:
        for p in PUMPS:
            for high in (False, True):
                prepare(folder, p, high)
            prepare(folder, p, True, 128)
    run(folder)
