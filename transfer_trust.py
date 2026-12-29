"""Geometry-normalized teacher residuals with out-of-pump confidence estimates."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.special import expit
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import torch
from optical_bias import (
    iq,
    positions,
    RADIUS,
    TRAIN,
    TEST,
    PUMPS,
    filtered,
    patches,
    physical,
    adapt,
    sites,
    maps,
    student,
    summarize,
    summarize_rows,
    HOLDOUT,
)


def velocity(ph, F):
    # Three ideal phase pairs transform back to the same Cartesian velocities
    # under a change of PRF, center frequency or projection geometry.
    return np.einsum("...ij,...kj->...ki", np.linalg.inv(F), ph)


def descriptors(v, co):
    scale = np.sqrt((v**2).sum(2).mean(1)).clip(1.0e-10)
    r = v / scale[:, None, None]
    i, j = np.triu_indices(3)
    gram = (r @ r.transpose(0, 2, 1))[:, i, j]
    return np.column_stack([gram, co.mean(-1), abs(co[:, :, 0] - co[:, :, 1])])


def observe(u, F):
    if u.shape[1:] != (9, 2, 32):
        raise ValueError("two-view 32-echo teacher required")
    filters = [
        filtered(u),
        sosfiltfilt(butter(4, 0.06, btype="highpass", output="sos"), u, axis=-1),
        u - u.mean(-1, keepdims=True),
    ]
    phase, co = [], []
    for h in filters:
        a, b = h[..., 1:], h[..., :-1]
        z = (a * b.conj()).sum((1, 3))
        phase.append(np.angle(z))
        co.append(
            abs(z)
            / np.sqrt((abs(a) ** 2).sum((1, 3)) * (abs(b) ** 2).sum((1, 3))).clip(
                1.0e-25
            )
        )
    v = velocity(np.stack(phase, 1), F)
    return v, descriptors(v, np.stack(co, 1))


def source(root, p, k):
    x = np.load(root / f"ensemble{p}_{k}.npz")
    xy = positions()
    angle = torch.Tensor(np.arctan2(xy[:, 0], xy[:, 1] + 1000 * RADIUS))
    F = iq.matrix(iq.instrument(49, "fixed"), angle).double().numpy()
    rows = []
    for h in range(2):
        v, f = observe(x["u"][..., h * 32 : h * 32 + 32], F)
        sl = slice(h * 8, h * 8 + 8)
        valid = x["ok"][sl]
        count = valid.sum((0, 1))
        y = (x["vel"][sl] * valid[..., None]).sum((0, 1)) / count.clip(1)[:, None]
        keep = count >= 6
        rows.append((v[keep], f[keep], y[keep]))
    return combine(rows)


def combine(rows):
    return tuple(map(np.concatenate, zip(*rows)))


class Correction:
    def __init__(self, data):
        v, x, y = data
        self.mu = x.mean(0)
        self.sd = x.std(0).clip(0.01)
        a = self.design(v, x).reshape(len(x) * 2, -1)
        self.beta = np.linalg.solve(
            a.T @ a + 0.05 * (v**2).sum() * np.eye(a.shape[1]),
            a.T @ (y - v[:, 0]).ravel(),
        )

    def design(self, v, x):
        z = np.column_stack([np.ones(len(x)), ((x - self.mu) / self.sd).clip(-4, 4)])
        return np.einsum("nki,nj->nikj", v, z).reshape(len(x), 2, -1)

    def predict(self, v, x):
        return v[:, 0] + self.design(v, x) @ self.beta


def wins(v, y, m):
    return ((m - y) ** 2).sum(1) < ((v[:, 0] - y) ** 2).sum(1)


class Trust:
    def __init__(self, groups):
        # Cross-fit a win probability. Nearest-neighbor support is a separate heuristic.
        audit = []
        for key, (v, x, y) in groups.items():
            others = combine([val for k, val in groups.items() if k != key])
            base = Correction(others)
            m = base.predict(v, x)
            d = self.distance(x, others[1], base.sd)
            audit.append((x, wins(v, y, m), d))
        self.base = Correction(combine(groups.values()))
        self.source = combine(groups.values())[1]
        x, hit, d = combine(audit)
        self.threshold = np.quantile(d, 0.9)
        z = self.features(x)

        def loss(w):
            r = z @ w
            return np.logaddexp(0, r).sum() - hit @ r + 2 * (w[1:] ** 2).sum()

        opt = minimize(
            loss,
            np.zeros(z.shape[1]),
            jac=lambda w: z.T @ (expit(z @ w) - hit) + 4 * np.r_[0, w[1:]],
            method="L-BFGS-B",
        )
        assert opt.success
        self.w = opt.x

    @staticmethod
    def distance(x, bank, sd):
        return np.partition(cdist(x / sd, bank / sd), 9, axis=1)[:, 9]

    def features(self, x):
        return np.column_stack(
            [np.ones(len(x)), ((x - self.base.mu) / self.base.sd).clip(-4, 4)]
        )

    def predict(self, v, x):
        m = self.base.predict(v, x)
        p = expit(self.features(x) @ self.w)
        d = self.distance(x, self.source, self.base.sd)
        weight = (2 * p - 1).clip(0, 1) * np.minimum(
            1, self.threshold / d.clip(1e-10)
        ) ** 2
        return (
            dict(
                Original=v[:, 0],
                Corrected=m,
                Fixed=v[:, 0] + 0.1 * (m - v[:, 0]),
                Gated=v[:, 0] + weight[:, None] * (m - v[:, 0]),
            ),
            p,
            weight,
        )


def audit(net, data):
    v, x, y = data
    methods, p, w = net.predict(v, x)
    hit = wins(v, y, methods["Corrected"])
    return dict(
        p=p.tolist(),
        weight=w.tolist(),
        win=hit.tolist(),
        **{tag: ((m - y) ** 2).sum(1).tolist() for tag, m in methods.items()},
    )


def distill(net, y, F):
    chunks = []
    for a, b in [(0, 32), (32, 0)]:
        grid, long = patches(y[..., a : a + 32])
        ids = np.argsort((abs(filtered(long)[:, 4]) ** 2).mean((1, 2)))[-80:]
        pred, _, w = net.predict(*observe(long[ids], F))
        short = patches(y[..., b : b + 32])[1][ids]
        x = physical(np.concatenate(np.split(short, 8, axis=-1)), F)
        chunks.append((x, np.tile(grid[ids] % 25, 8), pred, w))
    ix = np.argsort(np.concatenate([t[1] for t in chunks]), kind="stable")
    x = torch.cat([t[0] for t in chunks])[ix]
    output = []
    for start in [64, 80]:
        test = physical(patches(y[..., start : start + 4])[1], F)
        output.append(
            {
                tag: adapt(
                    x,
                    torch.tensor(
                        np.vstack([np.tile(t[2][tag], (8, 1)) for t in chunks])
                    )[ix],
                    test,
                )
                for tag in pred
            }
        )
    return output, float(np.mean([t[3] for t in chunks]))


def summarize_audit(groups):
    get = lambda name: np.concatenate([a[name] for a in groups])
    p = get("p")
    hit = get("win")
    return [
        len(p),
        p.mean(),
        hit.mean(),
        ((p - hit) ** 2).mean(),
        get("weight").mean(),
        *[
            np.sqrt(get(tag).mean())
            for tag in ["Original", "Corrected", "Fixed", "Gated"]
        ],
    ]


def run(root):
    torch.set_num_threads(1)
    groups = {p: combine([source(root, p, k) for k in TRAIN]) for p in PUMPS}
    tests = {}
    for p in PUMPS:
        net = Trust({k: v for k, v in groups.items() if k != p})
        tests[p] = audit(net, combine([source(root, p, k) for k in TEST]))
    net = Trust(groups)
    forecast = {}
    weights = {}
    extra = ("Acq0", "Acq1")

    def load(key):
        d = np.load(root / (key + "beams.npz"))
        return d["y"][:, [0, 3]], d["matrix"][[0, 3]] / 1000

    for key in HOLDOUT + extra:
        forecast[key], weights[key] = distill(net, *load(key))
    rows = []
    check = {}
    old = json.loads((iq.OUT / "optical_bias.json").read_text())
    for key in HOLDOUT + extra:
        v, _ = maps(root, key)
        for i, pred in enumerate(forecast[key], 1):
            grid, _, _ = sites(root, key, i)
            sel = (grid // 25 - 1) * 23 + grid % 25 - 1
            truth = torch.tensor(v[i, grid] * 1000, dtype=torch.double)
            start = [32, 64, 80][i]
            ref = next(
                r
                for r in old["waterloo"] + old["development"]
                if r["key"] == key and r["start"] == start
            )
            row = dict(
                key=key,
                start=start,
                speed=np.linalg.norm(truth.numpy(), axis=1).tolist(),
            )
            for tag, (m, c) in pred.items():
                row[tag] = summarize(*student((m[sel], c), truth), truth)
            np.testing.assert_allclose(
                row["Original"]["sq"], ref["Original"]["sq"], rtol=1.0e-6, atol=1.0e-8
            )
            rows.append(row)
        # Separate retrospective audit only. Compare the last 32 echoes to map 80.
        u, F = load(key)
        check[key] = audit(
            net, (*observe(patches(u[..., 64:96])[1][sel], F), truth.numpy())
        )
    (iq.OUT / "transfer_trust.json").write_text(
        json.dumps(
            dict(twente=tests, waterloo=check, students=rows, weights=weights),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    print(weights)
    audits = [
        list(tests.values()),
        [check[k] for k in HOLDOUT],
        [check[k] for k in extra],
    ]
    for group in audits:
        print(np.round(summarize_audit(group), 4))
    for j, (tag, c) in enumerate(
        zip(
            ["Original", "Corrected", "Fixed", "Gated"],
            ["#7188a6", "#b67239", "#a487b0", "#007964"],
        )
    ):
        vals = [summarize_audit(group)[5 + j] for group in audits]
        ax[0].bar(np.arange(3) + 0.21 * (j - 1), vals, 0.21, label=tag, color=c)
        for keys in [HOLDOUT, extra]:
            print(
                tag,
                keys,
                summarize_rows([r for r in rows if r["key"] in keys], tag, "speed"),
            )
        vals = [
            summarize_rows([r for r in rows if r["key"] == key], tag, "speed")[1]
            for key in HOLDOUT
        ]
        ax[2].bar(np.arange(4) + 0.21 * (j - 1), vals, 0.21, color=c)
    for j, (k, c) in enumerate(zip(["Predicted", "Observed"], ["#787387", "#287c98"])):
        ax[1].bar(
            np.arange(3) + 0.36 * (j - 0.5),
            [summarize_audit(g)[j + 1] for g in audits],
            0.36,
            color=c,
            label=k,
        )
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].set_ylim(0, 1)
    for a, title in zip(
        ax, ["Teacher RMSE (mm/s)", "Correction win probability", "Student RMSE (mm/s)"]
    ):
        labels = HOLDOUT if a == ax[2] else ["Twente", "Waterloo", "Dev."]
        a.set(title=title, xticks=range(len(labels)), xticklabels=labels)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(iq.OUT / "transfer_trust.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
