"""Estimate correlated teacher errors from repeated early Doppler ensembles."""

import sys, json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
from early_teacher import (
    filtered,
    patches,
    physical,
    adapt,
    HOLDOUT,
    student,
    summarize,
    summarize_rows,
    sites,
    maps,
    iq,
)


def teachers(u, F):
    if u.shape != (625, 2, 32):
        raise ValueError("one early half required")
    h = filtered(u)
    grid, p = patches(h)
    power = np.mean(abs(p[:, 4]) ** 2, axis=(1, 2))

    def lag(p):
        c = (p[..., 1:] * p[..., :-1].conj()).sum((1, 3))
        return np.angle(c) @ np.linalg.inv(F).T

    gentle = sosfiltfilt(butter(4, 0.06, btype="highpass", output="sos"), u, axis=-1)
    z = np.stack(
        [
            lag(p),
            lag(patches(gentle)[1]),
            lag(patches(u - u.mean(-1, keepdims=True))[1]),
        ],
        1,
    )
    return grid, power, z


def positive(a):
    w, Q = np.linalg.eigh((a + a.T) / 2)
    return (Q * w.clip(0)) @ Q.T


class Repeats:
    """z_h=H v + b + e_h, h=0,1. Independent errors across halves only."""

    def __init__(self, z, anchor=0, diagonal=False):
        if z.ndim != 4 or z.shape[0] != 2 or z.shape[-1] != 2:
            raise ValueError(
                "expected two aligned repeats, sites, teachers, components"
            )
        n = z.shape[2]
        self.H = np.tile(np.eye(2), (n, 1))
        self.center = z.mean((0, 1))
        self.mu = self.center.mean(0) if anchor is None else self.center[anchor]
        self.bias = self.center - self.mu
        # Across-half covariance of the average teacher estimates latent variance.
        a, b = (z - self.center).mean(2)
        self.V = positive(a.T @ b / (len(a) - 1)) + 25 * np.eye(2)
        diff = (z[0] - z[1]).reshape(len(a), -1)
        self.R = np.cov(diff.T) / 2 + 25 * np.eye(2 * n)
        if diagonal:
            self.R *= np.kron(np.eye(n), np.ones((2, 2)))
        self.K = np.linalg.solve(self.H @ self.V @ self.H.T + self.R, self.H @ self.V).T
        self.C = positive(self.V - self.K @ self.H @ self.V)

    def estimate(self, z):
        return self.mu + (z - self.center).reshape(len(z), -1) @ self.K.T


def fit(early, F):
    if early.shape != (625, 2, 64):
        raise ValueError("exactly 64 early echoes")
    info = [teachers(b, F) for b in np.split(early, 2, axis=-1)]
    ids = [np.argsort(r[1])[-80:] for r in info]
    union = np.union1d(*ids)
    z = np.stack([r[2][union] for r in info])
    models = {
        "Single": Repeats(z[:, :, :1]),
        "Joint": Repeats(z),
        "Block": Repeats(z, diagonal=True),
        "Consensus": Repeats(z, anchor=None),
    }
    data = []
    for h, (grid, power, v) in enumerate(info):
        sel = ids[h]
        u = patches(early[..., 32 * (1 - h) : 32 * (2 - h)])[1][sel]
        x = physical(np.concatenate(np.split(u, 8, axis=-1)), F)
        values = {"Original": v[sel, 0], "Average": v[sel].mean(1)}
        for name, model in models.items():
            values[name] = model.estimate(v[sel, : len(model.center)])
        data.append((x, np.tile(grid[sel] % 25, 8), values))
    ix = np.argsort(np.concatenate([r[1] for r in data]), kind="stable")
    X = torch.cat([r[0] for r in data])[ix]
    targets = {
        name: torch.tensor(np.vstack([np.tile(r[2][name], (8, 1)) for r in data]))[ix]
        for name in values
    }
    return X, targets, models, len(union)


def predict(y, F):
    x, targets, models, count = fit(y[..., :64], F)
    packets = []
    for start in [64, 80]:
        test = physical(patches(y[..., start : start + 4])[1], F)
        predictions = {}
        for name, target in targets.items():
            m, c = adapt(x, target, test)
            if name in models:
                if name == "Joint":
                    predictions["NoVariance"] = (m, c)
                c = c + torch.tensor(models[name].C)
            predictions[name] = (m, c)
        # Exploratory check for overconfidence following shrinkage.
        for name in ("Joint", "Single"):
            predictions[name + "OriginalCov"] = (
                predictions[name][0],
                predictions["Original"][1],
            )
        packets.append(predictions)
    model = models["Joint"]
    return packets, dict(
        sites=count,
        relative_bias=model.bias.tolist(),
        error_cov=model.R.tolist(),
        velocity_cov=model.V.tolist(),
    )


def run(root):
    torch.set_num_threads(1)
    forecasts = {}
    diag = {}
    for key in HOLDOUT:
        d = np.load(root / (key + "beams.npz"))
        forecasts[key], diag[key] = predict(
            d["y"][:, [0, 3]], d["matrix"][[0, 3]] / 1000
        )
    # References and historical scores are for the audit only.
    old = json.loads((iq.OUT / "teacher_error.json").read_text())["rows"]
    rows = []
    for key in HOLDOUT:
        v, _ = maps(root, key)
        for i, pred in enumerate(forecasts[key], 1):
            grid, _, _ = sites(root, key, i)
            sel = (grid // 25 - 1) * 23 + grid % 25 - 1
            truth = torch.tensor(v[i, grid] * 1000, dtype=torch.double)
            start = [32, 64, 80][i]
            ref = next(r for r in old if r["key"] == key and r["start"] == start)
            row = dict(
                key=key,
                start=start,
                depth=ref["depth"],
                Simulation=ref["Joint"],
                bias={},
            )
            for name, (m, c) in pred.items():
                row[name] = summarize(*student((m[sel], c), truth), truth)
                row["bias"][name] = (m[sel] - truth).mean(0).tolist()
            np.testing.assert_allclose(
                row["Original"]["sq"], ref["IQ"]["sq"], rtol=1e-6
            )
            rows.append(row)
    (iq.OUT / "multi_teacher.json").write_text(
        json.dumps(dict(diagnostics=diag, rows=rows), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    names = ["Original", "Single", "Joint", "Consensus"]
    for tag in [
        *names,
        "Simulation",
        "Block",
        "Average",
        "NoVariance",
        "JointOriginalCov",
        "SingleOriginalCov",
    ]:
        print(tag, np.round(summarize_rows(rows, tag), 3))
        if tag not in names:
            continue
        vals = []
        for key in HOLDOUT:
            part = [r for r in rows if r["key"] == key]
            stats = summarize_rows(part, tag)
            bias = np.linalg.norm(np.mean([r["bias"][tag] for r in part], 0))
            vals.append([stats[1], bias, stats[3]])
        print(np.round(vals, 3))
        j = names.index(tag)
        for a, v in zip(ax, np.array(vals).T):
            a.bar(
                np.arange(4) + 0.2 * (j - 1.5),
                v,
                0.2,
                color=["#7086a6", "#be7134", "#008172", "#835181"][j],
                label=tag,
            )
    for a, title in zip(
        ax, ["Vector RMSE (mm/s)", "Norm of mean error (mm/s)", "80% marginal coverage"]
    ):
        a.set(title=title, xticks=range(4), xticklabels=HOLDOUT)
        a.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(0.8, color=".3", ls="--")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(iq.OUT / "multi_teacher.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
