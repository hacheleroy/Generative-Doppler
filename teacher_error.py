"""Model joint velocity and long-ensemble errors before four-echo distillation."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
import torch
from early_teacher import (
    patches,
    physical,
    filtered,
    sites,
    maps,
    HOLDOUT,
    adapt,
    student,
    summarize,
    summarize_rows,
    iq,
)


def observe(u, F):
    # The original 32-echo teacher plus auxiliary views of its reliability.
    if u.shape[1:] != (9, 2, 32):
        raise ValueError("32-echo teacher patches required")
    h = filtered(u)
    power = np.mean(abs(h[:, 4]) ** 2, axis=(1, 2))

    def lag(x):
        c = (x[..., 1:] * x[..., :-1].conj()).sum((1, 3))
        energy = (abs(x[..., 1:]) ** 2).sum((1, 3)) * (abs(x[..., :-1]) ** 2).sum(
            (1, 3)
        )
        return np.angle(c), abs(c) / np.sqrt(energy.clip(1e-30))

    ph, quality = lag(h)
    alt, coh = lag(u - u.mean(-1, keepdims=True))
    return (
        power,
        ph @ np.linalg.inv(F).T,
        np.column_stack([np.cos(alt), np.sin(alt), coh, quality]),
    )


def simulator(F, batches, seed):
    # Local blood spectrum around a common 2D velocity, slow tissue and noise.
    rng = np.random.default_rng(seed)

    def cn(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)

    rows = []
    for _ in range(batches):
        n = 128
        v = rng.uniform(-1, 1, (n, 2)) * [900, 140]
        t = np.arange(32)
        phase = (v @ F.T)[:, None, :, None]
        spread = rng.uniform(0.015, 0.42, (n, 1, 1, 1))
        rates = phase + spread * rng.normal(size=(n, 9, 2, 5))
        u = (cn(rates.shape)[..., None] * np.exp(1j * rates[..., None] * t)).sum(
            3
        ) / np.sqrt(5)
        u += (
            cn((n, 9, 2, 1))
            * rng.uniform(0, 6, (n, 1, 1, 1))
            * np.exp(1j * t * rng.normal(size=(n, 1, 2, 1)) * 0.035)
        )
        u += cn(u.shape) * rng.uniform(0.01, 0.7, (n, 1, 1, 1))
        _, z, f = observe(u, F)
        rows.append((v, z, f))
    return tuple(np.vstack(a) for a in zip(*rows))


def condition(mu, cov, z):
    # h=[v,e], observe z=v+e. The conditional covariance is singular in 4D.
    H = np.hstack([np.eye(2)] * 2)
    gain = np.linalg.solve(H @ cov @ H.T, H @ cov).transpose(0, 2, 1)
    m = mu + np.einsum("bij,bj->bi", gain, z - mu @ H.T)
    c = cov - gain @ H @ cov
    return m, 0.5 * (c + c.transpose(0, 2, 1))


class Joint:
    def __init__(self, v, z, f):
        self.h = np.hstack([v, z - v])
        self.scale = f.std(0).clip(1.0e-5)
        self.tree = cKDTree(f / self.scale)

    def predict(self, z, f, independent=False):
        # Local empirical Gaussian of velocity AND error, given auxiliary IQ statistics.
        ids = self.tree.query(f / self.scale, k=192)[1]
        h = self.h[ids]
        mu = h.mean(1)
        r = h - mu[:, None]
        cov = r.transpose(0, 2, 1) @ r / (len(ids[0]) - 1) + 25 * np.eye(4)
        if independent:
            cov[:, :2, 2:] = 0
            cov[:, 2:, :2] = 0
        return condition(mu, cov, z)


def distill(net, y, F):
    # Only early IQ enters adaptation. Students never see their own teacher frames.
    chunks = []
    for a, b in [(0, 32), (32, 0)]:
        grid, long = patches(y[..., a : a + 32])
        power, z, f = observe(long, F)
        ids = np.argsort(power)[-80:]
        _, short = patches(y[..., b : b + 32])
        x = physical(
            np.concatenate([short[ids, ..., k : k + 4] for k in range(0, 32, 4)]), F
        )
        chunk = dict(x=x, position=np.tile(grid[ids] % 25, 8))
        for name in ("Independent", "Joint"):
            m, c = net.predict(z[ids], f[ids], name == "Independent")
            chunk[name] = (
                torch.tensor(np.tile(m[:, :2], (8, 1))),
                torch.tensor(c[:, :2, :2].mean(0)),
            )
        chunks.append(chunk)
    x = torch.cat([r["x"] for r in chunks])
    ix = np.argsort(np.concatenate([r["position"] for r in chunks]), kind="stable")
    result = []
    for start in (64, 80):
        _, packet = patches(y[..., start : start + 4])
        test = physical(packet, F)
        pred = {}
        for name in ("Independent", "Joint"):
            target = torch.cat([r[name][0] for r in chunks])
            m, c = adapt(x[ix], target[ix], test)
            # Law of total variance with a common, site-averaged error term.
            pred[name] = (m, c + torch.stack([r[name][1] for r in chunks]).mean(0))
            if name == "Joint":
                pred["MeanOnly"] = (m, c)
        result.append(pred)
    return result


def run(root):
    torch.set_num_threads(1)
    F = np.load(root / "Acq2beams.npz")["matrix"][[0, 3]] / 1000
    net = Joint(*simulator(F, 96, 630))
    v, z, f = simulator(F, 16, 631)
    audit = {}
    for tag in ("Raw", "Independent", "Joint"):
        pred = z if tag == "Raw" else net.predict(z, f, tag == "Independent")[0][:, :2]
        audit[tag] = dict(
            rmse=float(np.sqrt(np.mean(((pred - v) ** 2).sum(1)))),
            slow=float(
                np.mean(
                    np.linalg.norm(pred[np.linalg.norm(v, axis=1) < 200], axis=1)
                    - np.linalg.norm(v[np.linalg.norm(v, axis=1) < 200], axis=1)
                )
            ),
        )
    print(audit, flush=True)
    predictions = {}
    for key in HOLDOUT:
        d = np.load(root / (key + "beams.npz"))
        assert np.allclose(d["matrix"][[0, 3]] / 1000, F)
        predictions[key] = distill(net, d["y"][:, [0, 3]], F)
    prev = json.loads((iq.OUT / "early_teacher.json").read_text())["rows"]
    rows = []
    for key in HOLDOUT:
        v, _ = maps(root, key)
        for i, pred in enumerate(predictions[key], 1):
            t = (32, 64, 80)[i]
            grid, _, _ = sites(root, key, i)
            sel = (grid // 25 - 1) * 23 + grid % 25 - 1
            truth = torch.tensor(v[i, grid] * 1000, dtype=torch.double)
            old = next(r for r in prev if r["key"] == key and r["start"] == t)
            row = {
                k: old[k] for k in ["key", "start", "speed", "depth", "IQ", "Adapted"]
            }
            for k, (m, c) in pred.items():
                row[k] = summarize(*student((m[sel], c), truth), truth)
            # Reconstruct the uncorrected IQ control for signed bias diagnostics.
            from early_teacher import fit_pairs

            raw = np.load(root / (key + "beams.npz"))["y"][:, [0, 3]]
            x, a = fit_pairs(raw[..., :64], F, physical)
            test = physical(patches(raw[..., t : t + 4])[1], F)
            base = adapt(x, a, test)[0][sel]
            np.testing.assert_allclose(
                (base - truth).square().sum(1),
                row["IQ"]["sq"],
                rtol=1.0e-6,
                atol=1.0e-6,
            )
            row["bias"] = {
                k: (u - truth).mean(0).tolist()
                for k, u in [
                    ("IQ", base),
                    ("Joint", pred["Joint"][0][sel]),
                    ("Independent", pred["Independent"][0][sel]),
                ]
            }
            rows.append(row)
    (iq.OUT / "teacher_error.json").write_text(
        json.dumps(dict(rows=rows, synthetic=audit), allow_nan=False)
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (k, c) in enumerate(
        zip(["IQ", "Independent", "Joint"], ["#7c8eaa", "#c67939", "#007964"])
    ):
        label = ["Original teacher", "Zero cross-covariance", "Joint"][j]
        print(k, np.round(summarize_rows(rows, k), 3))
        vals = []
        for key in HOLDOUT:
            part = [r for r in rows if r["key"] == key]
            stats = summarize_rows(part, k)
            bias = np.linalg.norm(np.mean([r["bias"][k] for r in part], 0))
            vals.append([stats[1], bias, stats[3]])
        print(np.round(vals, 3))
        for a, val in zip(ax, np.array(vals).T):
            a.bar(np.arange(4) + 0.26 * (j - 1), val, 0.25, color=c, label=label)
    print("MeanOnly", summarize_rows(rows, "MeanOnly"))
    for a, title in zip(
        ax, ["Vector RMSE (mm/s)", "Norm of mean bias (mm/s)", "80% marginal coverage"]
    ):
        a.set(title=title, xticks=range(4), xticklabels=HOLDOUT)
        a.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(0.8, color=".3", ls="--")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False
    )
    fig.savefig(iq.OUT / "teacher_error.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
