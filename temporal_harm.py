"""Cross-fitted risk of teacher degradation from disjoint 16-pulse estimates."""

import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scipy.optimize import minimize
import torch
from transfer_trust import (
    Correction,
    source,
    combine,
    observe,
    filtered,
    velocity,
    positions,
    RADIUS,
    iq,
    PUMPS,
    TRAIN,
    TEST,
    HOLDOUT,
    physical,
    patches,
    adapt,
    maps,
    sites,
    student,
    summarize,
    summarize_rows,
)


def half(u, F):
    if u.shape[1:] != (9, 2, 16):
        raise ValueError("16 pulses per half")
    vs = []
    for h in (filtered(u), u - u.mean(-1, keepdims=True)):
        lag = (h[..., 1:] * h[..., :-1].conj()).sum((1, 3))
        vs.append(np.angle(lag))
    return velocity(np.stack(vs, 1), F)


def temporal(u, F):
    # Filter each half separately to avoid sharing data via padding.
    a, b = half(u[..., :16], F), half(u[..., 16:], F)
    norm = lambda x: np.linalg.norm(x, axis=-1)
    return np.column_stack(
        (
            np.log1p(norm(a - b)),
            norm(a - b) / (norm(a) + norm(b) + 1.0e-6),
            (a * b).sum(-1) / (norm(a) * norm(b) + 1.0e-6),
            abs(norm(a) - norm(b)) / (norm(a) + norm(b) + 1.0e-6),
        )
    )


def optical(root, p, k):
    v, x, y = source(root, p, k)
    d = np.load(root / f"ensemble{p}_{k}.npz")
    xy = positions()
    angle = torch.Tensor(np.arctan2(xy[:, 0], xy[:, 1] + 1000 * RADIUS))
    F = iq.matrix(iq.instrument(49, "fixed"), angle).double().numpy()
    rows = []
    for h in range(2):
        keep = d["ok"][8 * h : 8 * h + 8].sum((0, 1)) >= 6
        rows.append(temporal(d["u"][..., 32 * h : 32 * h + 32], F)[keep])
    return v, x, y, np.vstack(rows)


def harm(v, y, m):
    return ((m - y) ** 2).sum(1) > ((v[:, 0] - y) ** 2).sum(1)


class Logistic:
    def __init__(self, x, y):
        self.center = x.mean(0)
        self.scale = x.std(0).clip(0.01)
        a = self.design(x)

        def loss(w):
            z = a @ w
            return (
                np.logaddexp(0, z).sum() - y @ z + 2 * w[1:] @ w[1:],
                a.T @ (expit(z) - y) + 4 * np.r_[0, w[1:]],
            )

        fit = minimize(loss, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B")
        assert fit.success
        self.w = fit.x

    def design(self, x):
        return np.column_stack(
            [np.ones(len(x)), ((x - self.center) / self.scale).clip(-4, 4)]
        )

    def predict(self, x):
        return expit(self.design(x) @ self.w)


class Risk:
    def __init__(self, groups):
        rows = []
        for key, (v, x, y, t) in groups.items():
            m = Correction(
                combine([row[:3] for k, row in groups.items() if k != key])
            ).predict(v, x)
            rows.append((x, t, harm(v, y, m)))
        x, t, h = combine(rows)
        self.base = Correction(combine([r[:3] for r in groups.values()]))
        self.static = Logistic(x, h)
        self.dynamic = Logistic(np.c_[x, t], h)

    def predict(self, v, x, t):
        old = v[:, 0]
        m = self.base.predict(v, x)
        p = self.static.predict(x)
        q = self.dynamic.predict(np.c_[x, t])
        gate = lambda r, limit: np.where((r < limit)[:, None], m, old)
        return (
            dict(
                Original=old,
                Corrected=m,
                Static=gate(p, 0.5),
                Temporal=gate(q, 0.5),
                Cautious=gate(q, 0.25),
            ),
            p,
            q,
        )


def audit(net, data):
    v, x, y, t = data
    methods, p, q = net.predict(v, x, t)
    return dict(
        p=p.tolist(),
        q=q.tolist(),
        harm=harm(v, y, methods["Corrected"]).tolist(),
        **{k: ((a - y) ** 2).sum(1).tolist() for k, a in methods.items()},
    )


def stats(rows):
    get = lambda k: np.concatenate([r[k] for r in rows])
    h = get("harm")
    out = dict(n=len(h), harm=h.mean())
    for k in ("p", "q"):
        p = get(k)
        out[k] = dict(
            mean=p.mean(),
            brier=((p - h) ** 2).mean(),
            auc=(
                (rankdata(p)[h].mean() - (h.sum() + 1) / 2) / (~h).sum()
                if 0 < h.sum() < len(h)
                else None
            ),
        )
    return out


def distill(net, y, F):
    chunks = []
    for a, b in [(0, 32), (32, 0)]:
        grid, long = patches(y[..., a : a + 32])
        ids = np.argsort((abs(filtered(long)[:, 4]) ** 2).mean((1, 2)))[-80:]
        pred, _, w = net.predict(*observe(long[ids], F), temporal(long[ids], F))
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
    return output, np.concatenate([t[3] for t in chunks]).tolist()


def train(root):
    torch.set_num_threads(1)
    groups = {p: combine([optical(root, p, k) for k in TRAIN]) for p in PUMPS}
    tests = []
    for p in PUMPS:
        net = Risk({k: v for k, v in groups.items() if k != p})
        tests.append(
            dict(pump=p, **audit(net, combine([optical(root, p, k) for k in TEST])))
        )
    return Risk(groups), tests


def run(root):
    net, tests = train(root)
    extra = ("Acq0", "Acq1")

    def load(key):
        d = np.load(root / (key + "beams.npz"))
        return d["y"][:, [0, 3]], d["matrix"][[0, 3]] / 1000

    early, forecast = {}, {}
    for key in HOLDOUT + extra:
        forecast[key], early[key] = distill(net, *load(key))
    rows, late = [], {}
    old = json.loads((iq.OUT / "transfer_trust.json").read_text())
    for key in HOLDOUT + extra:
        v, _ = maps(root, key)
        for i, pred in enumerate(forecast[key], 1):
            grid, _, _ = sites(root, key, i)
            sel = (grid // 25 - 1) * 23 + grid % 25 - 1
            truth = torch.tensor(v[i, grid] * 1000, dtype=torch.double)
            start = [32, 64, 80][i]
            row = dict(
                key=key,
                start=start,
                speed=np.linalg.norm(truth.numpy(), axis=1).tolist(),
            )
            ref = next(
                r for r in old["students"] if r["key"] == key and r["start"] == start
            )
            for tag, (m, c) in pred.items():
                row[tag] = summarize(*student((m[sel], c), truth), truth)
                if tag in ref:
                    np.testing.assert_allclose(
                        row[tag]["sq"], ref[tag]["sq"], rtol=1.0e-6, atol=1.0e-8
                    )
            rows.append(row)
        u, F = load(key)
        patch = patches(u[..., 64:96])[1][sel]
        late[key] = audit(net, (*observe(patch, F), truth.numpy(), temporal(patch, F)))
    groups = [tests, [late[k] for k in HOLDOUT], [late[k] for k in extra]]
    summary = [stats(g) for g in groups]
    print(summary)
    (iq.OUT / "temporal_harm.json").write_text(
        json.dumps(
            dict(optical=tests, early=early, students=rows, late=late, summary=summary),
            allow_nan=False,
        )
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(
            ["Original", "Corrected", "Static", "Temporal", "Cautious"],
            ["#748baa", "#bb7538", "#aa87b2", "#007964", "#41475f"],
        )
    ):
        teacher = [
            np.sqrt(np.mean(np.concatenate([a[tag] for a in g]))) for g in groups
        ]
        students = [
            summarize_rows([r for r in rows if r["key"] in keys], tag, "speed")
            for keys in [HOLDOUT, extra]
        ]
        print(tag, np.round(teacher, 3), np.round(students, 4))
        for a, val in zip(ax[:2], [teacher, [s[1] for s in students]]):
            a.bar(np.arange(len(val)) + 0.16 * (j - 2), val, 0.16, label=tag, color=c)
    for j, (name, c) in enumerate(
        zip(["Static", "Temporal", "Observed"], ["#aa87b2", "#007964", "#777777"])
    ):
        ax[2].bar(
            np.arange(3) + 0.25 * (j - 1),
            [s["harm"] if j == 2 else s["pq"[j]]["mean"] for s in summary],
            0.25,
            color=c,
            label=name,
        )
    ax[2].set_ylim(0, 1.35)
    ax[2].set_yticks(np.arange(0, 1.01, 0.2))
    ax[2].legend(frameon=False, fontsize=8, ncol=2)
    for j, (a, t) in enumerate(
        zip(ax, ["Teacher RMSE (mm/s)", "Four-echo RMSE (mm/s)", "Risk of degradation"])
    ):
        labels = ["Waterloo", "Dev."] if j == 1 else ["Twente", "Waterloo", "Dev."]
        a.set(xticks=range(len(labels)), xticklabels=labels, title=t)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(iq.OUT / "temporal_harm.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
