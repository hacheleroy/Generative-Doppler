"""Estimate shared teacher bias from Twente optics and test four-echo transfer."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
import matplotlib.pyplot as plt
from early_teacher import (
    patches,
    physical,
    filtered,
    adapt,
    HOLDOUT,
    student,
    summarize,
    summarize_rows,
    sites,
    maps,
    iq,
)
from registered_flow import positions, RADIUS

PUMPS = [80, 120, 160]
TRAIN = [0, 64, 128, 256]
TEST = [384, 448]
TAGS = ["Mean", "Offset", "Phase", "Conditional"]


def statistics(u):
    if u.shape[1:] != (9, 2, 32):
        raise ValueError("two-view 32-echo patches required")
    a = filtered(u)
    b = sosfiltfilt(butter(4, 0.06, btype="highpass", output="sos"), u, axis=-1)
    c = u - u.mean(-1, keepdims=True)

    def lag(x):
        z = (x[..., 1:] * x[..., :-1].conj()).sum((1, 3))
        return np.angle(z), abs(z) / (abs(x[..., 1:]) ** 2).sum((1, 3)).clip(1e-30)

    ph, co = map(np.stack, zip(*[lag(x) for x in (a, b, c)]))
    center = ph.mean(0)
    return center, np.column_stack([center, ph.std(0), co.mean(0), co.std(0)])


def project(F, z):
    return np.einsum("nij,nj->ni", F, z)


def twente(root, p, k):
    x = np.load(root / f"ensemble{p}_{k}.npz")
    xy = positions()
    angle = torch.Tensor(np.arctan2(xy[:, 0], xy[:, 1] + 1000 * RADIUS))
    F = iq.matrix(iq.instrument(49, "fixed"), angle).double().numpy()
    rows = []
    for h in range(2):
        u = x["u"][..., h * 32 : h * 32 + 32]
        sl = slice(h * 8, h * 8 + 8)
        valid = x["ok"][sl]
        count = valid.sum((0, 1))
        v = (x["vel"][sl] * valid[..., None]).sum((0, 1)) / count.clip(1)[:, None]
        z, f = statistics(u)
        keep = count >= 6
        rows.append((F[keep], z[keep], f[keep], v[keep]))
    return tuple(map(np.concatenate, zip(*rows)))


class Bias:
    def __init__(self, data):
        F, z, f, v = map(np.concatenate, zip(*data))
        e = z - project(F, v)
        self.count = len(e)
        self.source_mean = v.mean(0)
        self.offset = project(np.linalg.inv(F), e).mean(0)
        self.phase = e.mean(0)
        self.m = f.mean(0)
        self.s = f.std(0).clip(0.001)
        a = (f - self.m) / self.s
        self.beta = np.linalg.solve(
            a.T @ a + 0.05 * len(a) * np.eye(a.shape[1]), a.T @ (e - self.phase)
        )

    def correct(self, F, z, f):
        inv = np.linalg.inv(F)
        mean = project(inv, z)
        pred = self.phase + ((f - self.m) / self.s).clip(-4, 4) @ self.beta
        return dict(
            Mean=mean,
            Offset=mean - self.offset,
            Phase=project(inv, z - self.phase),
            Conditional=project(inv, z - pred),
        )


def transfer(net, y, F):
    # No target maps in fitting. Opposite-half four-echo packets only.
    batches = []
    for a, b in [(0, 32), (32, 0)]:
        grid, long = patches(y[..., a : a + 32])
        power = (abs(filtered(long)[:, 4]) ** 2).mean((1, 2))
        ids = np.argsort(power)[-80:]
        z, f = statistics(long[ids])
        v = net.correct(np.broadcast_to(F, (len(ids), 2, 2)), z, f)
        v["Original"] = (
            np.angle(
                (
                    filtered(long[ids])[..., 1:] * filtered(long[ids])[..., :-1].conj()
                ).sum((1, 3))
            )
            @ np.linalg.inv(F).T
        )
        short = patches(y[..., b : b + 32])[1][ids]
        x = physical(np.concatenate(np.split(short, 8, axis=-1)), F)
        batches.append((x, np.tile(grid[ids] % 25, 8), v))
    ix = np.argsort(np.concatenate([t[1] for t in batches]), kind="stable")
    x = torch.cat([t[0] for t in batches])[ix]
    targets = {
        k: torch.tensor(np.vstack([np.tile(t[2][k], (8, 1)) for t in batches]))[ix]
        for k in v
    }
    output = []
    for start in [64, 80]:
        test = physical(patches(y[..., start : start + 4])[1], F)
        output.append({tag: adapt(x, label, test) for tag, label in targets.items()})
    return output


def run(root):
    torch.set_num_threads(1)
    source = {(p, k): twente(root, p, k) for p in PUMPS for k in TRAIN}
    optical = []
    for p in PUMPS:
        net = Bias([r for (q, _), r in source.items() if q != p])
        for k in TEST:
            F, z, f, v = twente(root, p, k)
            estimates = net.correct(F, z, f)
            estimates["SourceMean"] = np.broadcast_to(net.source_mean, v.shape)
            optical.append(
                dict(
                    pump=p,
                    start=k,
                    errors={tag: (est - v).tolist() for tag, est in estimates.items()},
                )
            )
    net = Bias(list(source.values()))
    print("training", net.count, net.offset, net.phase, flush=True)
    forecasts = {}
    extra = ("Acq0", "Acq1")
    for key in HOLDOUT + extra:
        d = np.load(root / (key + "beams.npz"))
        forecasts[key] = transfer(net, d["y"][:, [0, 3]], d["matrix"][[0, 3]] / 1000)
    old = json.loads((iq.OUT / "multi_teacher.json").read_text())["rows"]
    rows = []
    development = []
    for key in HOLDOUT + extra:
        v, _ = maps(root, key)
        for i, pred in enumerate(forecasts[key], 1):
            grid, _, _ = sites(root, key, i)
            sel = (grid // 25 - 1) * 23 + grid % 25 - 1
            truth = torch.tensor(v[i, grid] * 1000, dtype=torch.double)
            start = [32, 64, 80][i]
            ref = next(
                (r for r in old if r["key"] == key and r["start"] == start), None
            )
            row = dict(
                key=key,
                start=start,
                depth=ref["depth"] if ref else [0.0] * len(grid),
                bias={},
            )
            for name, (m, c) in pred.items():
                row[name] = summarize(*student((m[sel], c), truth), truth)
                row["bias"][name] = (m[sel] - truth).mean(0).tolist()
            if ref is None:
                assert key in extra
                row.pop("depth")
                development.append(row)
                continue
            for a, b in [("Original", "Original"), ("Mean", "Average")]:
                np.testing.assert_allclose(
                    row[a]["sq"], ref[b]["sq"], rtol=1e-6, atol=1e-8
                )
            rows.append(row)
    result = dict(
        source_count=net.count,
        offset=net.offset.tolist(),
        phase=net.phase.tolist(),
        twente=optical,
        waterloo=rows,
        development=development,
    )
    (iq.OUT / "optical_bias.json").write_text(json.dumps(result, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(TAGS, ["#758baa", "#a85b34", "#6f5497", "#007964"])
    ):

        def errors(p):
            return np.concatenate([r["errors"][tag] for r in optical if r["pump"] == p])

        pooled = np.concatenate([errors(p) for p in PUMPS])
        rmse = lambda e: np.sqrt((e**2).sum(1).mean())
        bias = lambda e: np.linalg.norm(e.mean(0))
        print(
            tag,
            "Twente",
            len(pooled),
            rmse(pooled),
            pooled.mean(0),
            "Waterloo",
            summarize_rows(rows, tag),
        )
        groups = [errors(p) for p in PUMPS]
        for a, fn, title in zip(
            ax[:2], [bias, rmse], ["Twente mean error norm", "Twente teacher RMSE"]
        ):
            a.bar(
                np.arange(3) + 0.2 * (j - 1.5),
                [fn(e) for e in groups],
                0.2,
                label=tag,
                color=c,
            )
            a.set(
                xticks=range(3),
                xticklabels=PUMPS,
                title=title,
                xlabel="Held-out pump (V)",
            )
        vals = [
            summarize_rows([r for r in rows if r["key"] == key], tag)[1]
            for key in HOLDOUT
        ]
        print(vals, flush=True)
        ax[2].bar(np.arange(4) + 0.2 * (j - 1.5), vals, 0.2, label=tag, color=c)
    ax[2].set(
        xticks=range(4),
        xticklabels=HOLDOUT,
        title="Waterloo student RMSE",
        xlabel="Four echoes",
    )
    for a in ax:
        a.set_ylabel("mm/s")
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(iq.OUT / "optical_bias.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
