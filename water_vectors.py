"""Vector consistency against estimated maps, distinct from spectral forecasting."""

from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import json, sys
from generative import OUT


def lag(y):
    u = y[:, :, 1:]
    v = y[:, :, :-1]
    return (u * v.conj()).sum(-1) / np.sqrt(
        (abs(u) ** 2).sum(-1) * (abs(v) ** 2).sum(-1)
    ).clip(min=1e-30)


def filtered(y):
    return sosfiltfilt(butter(4, 0.12, btype="highpass", output="sos"), y, axis=-1)


def vector(y, G):
    return np.angle(lag(y)) @ np.linalg.pinv(G).T


def feat(y):
    q = y - y.mean(-1, keepdims=True)
    r = lag(q)
    mix = np.linalg.norm(q, axis=-1) / np.linalg.norm(y, axis=-1).clip(min=1e-15)
    return np.column_stack([r.real, r.imag, np.angle(r), np.log(mix.clip(min=1e-6))])


def estimate(y, G):
    # Train only on the leftmost 11 columns and the first 64 frames.
    left = np.arange(len(y)) % 25 < 11
    early = y[left, :, :64]
    proxy = vector(filtered(early), G)
    train = np.vstack([feat(early[:, :, j : j + 4]) for j in range(0, 64, 4)])
    target = np.tile(proxy, (16, 1))
    mean, sd = train.mean(0), train.std(0).clip(min=1e-5)
    X = (train - mean) / sd
    w = np.linalg.solve(
        X.T @ X + 50 * np.eye(X.shape[1]), X.T @ (target - target.mean(0))
    )
    short = y[:, :, 64:68]
    return dict(
        Zero=np.zeros((len(y), 2)),
        Mean=np.broadcast_to(proxy.mean(0), (len(y), 2)),
        Short=vector(short - short.mean(-1, keepdims=True), G),
        Local=(feat(short) - mean) / sd @ w + target.mean(0),
        Long=vector(filtered(y[:, :, 32:96]), G),
    )


def maps(folder, k):
    co = np.load(folder / (k + "coords.npy"))
    z, x = np.meshgrid(
        np.linspace(0.006, 0.026, 25), np.linspace(-0.012, 0.012, 25), indexing="ij"
    )
    points = np.column_stack([z.ravel(), x.ravel()])

    def read(name):
        a = np.load(folder / (k + name + ".npy"))
        return RegularGridInterpolator(
            (co[:, 0, 2], co[0, :, 0]), a.transpose(1, 2, 0)
        )(points).T

    return np.stack([read("vector_velocity_x"), read("vector_velocity_z")], -1), read(
        "power_doppler"
    )


def compare(est, v, p):
    mask = np.arange(len(p)) % 25 >= 14
    mask &= p >= np.quantile(p[mask], 0.85)
    r = {"points": int(mask.sum())}
    for key, a in est.items():
        d = (a - v)[mask]
        r[key] = dict(
            rmse=float(np.sqrt((d * d).sum(-1).mean())),
            components=np.sqrt((d * d).mean(0)).tolist(),
            bias=d.mean(0).tolist(),
        )
    return r


def main(folder):
    report = {}
    for k in ["Acq0", "Acq1"]:
        a = np.load(folder / (k + "beams.npz"))
        est = estimate(a["y"], a["matrix"])
        v, p = maps(folder, k)
        report[k] = {t: compare(est, b, c) for t, b, c in zip([32, 64, 80], v, p)}
        print(k, report[k][64])
    (OUT / "vectors.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    files = json.loads((OUT / "online.json").read_text())["files"]
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    colors = ["#445775", "#c77c39", "#008574", "#794492", "#4989b2"]
    for a, key, title in zip(
        ax[:2], ["crps", "coverage90"], ["A   Spectral CRPS", "B   Coverage at 90%"]
    ):
        for i, tag in enumerate(["Frozen", "Half", "Local"]):
            a.scatter(
                np.arange(5) + 0.18 * (i - 1),
                [f[tag][key] for f in files.values()],
                label=tag,
                color=colors[i],
                s=38,
            )
        a.axvline(2.5, ls=":", color=".6")
        a.set_xticks(range(5), ["M17", "M18", "M19", "W0", "W1"])
        a.set_title(title, fontsize=11)
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].axhline(0.9, ls="--", color="0.5")
    for j, key in enumerate(est):
        ax[2].bar(
            np.arange(2) + 0.16 * (j - 2),
            [a[64][key]["rmse"] for a in report.values()],
            0.15,
            label=key,
            color=colors[j],
        )
    ax[2].set_xticks([0, 1], ["W0", "W1"])
    ax[2].set_title("C   Vector RMSE (m/s)", fontsize=11)
    ax[2].legend(frameon=False, ncol=3, fontsize=7)
    ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.3)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "online.png", dpi=180)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
