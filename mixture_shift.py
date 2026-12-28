"""Conditional Gaussian mixtures and acoustic novelty calibration on Twente."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.special import logsumexp, softmax, ndtr
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import blood_dynamics as bd
import regime_dynamics as rd
from blood_dynamics import load, features, iq, TRAIN, TEST, PUMPS, LAGS, hi

TAGS = ["Moment", "Mixture", "Global", "Shift"]


def inputs(x):
    # Complex lag-one features, averaged over sectors, locally and globally.
    local = x[..., 5:11].reshape(*x.shape[:2], 3, 2).mean(-1)
    g = local.mean(1)
    return g, np.concatenate(
        [np.broadcast_to(g[:, None], local.shape), x[..., :2], local], -1
    )


def acoustic(rows):
    x = np.concatenate([inputs(r["x"])[0] for r in rows])
    sd = x.std(0).clip(0.025)
    pool = x / sd
    windows = np.repeat([r["start"] for r in rows], 16)
    d = cdist(pool, pool)
    d[windows[:, None] == windows] = np.inf
    limit = np.quantile(np.partition(d, 4)[:, 4], 0.95)
    return pool, sd, limit


def novelty(ref, g):
    pool, sd, limit = ref
    return np.partition(cdist(g / sd, pool), 4)[:, 4] / max(limit, 1e-8)


def examples(rows, h, ref):
    X = []
    Y = []
    D = []
    for r in rows:
        g, x = inputs(r["x"][: 16 - h])
        mask = r["ok"][h:]
        X.append(x[mask])
        Y.append(r["y"][h:][mask])
        D.append(novelty(ref, g)[np.where(mask)[0]])
    return tuple(map(np.concatenate, [X, Y, D]))


def logpdf(x, m, c):
    r = x[:, None] - m
    return -0.5 * (
        np.linalg.slogdet(c)[1] + np.einsum("nki,kij,nkj->nk", r, np.linalg.inv(c), r)
    )


def fit(x, y):
    # Deterministic initialization by lateral velocity tertiles.
    z = np.c_[x, y]
    center = z.mean(0)
    sd = z.std(0).clip(1e-5)
    z = (z - center) / sd
    resp = np.eye(3)[np.searchsorted(np.quantile(y[:, 0], [1 / 3, 2 / 3]), y[:, 0])]
    for _ in range(35):
        count = resp.sum(0).clip(1e-9)
        prior = count / len(z)
        m = resp.T @ z / count[:, None]
        d = z[:, None] - m
        c = np.einsum("nk,nki,nkj->kij", resp, d, d) / count[
            :, None, None
        ] + 0.025 * np.eye(z.shape[1])
        resp = softmax(logpdf(z, m, c) + np.log(prior), axis=1)
    return center, sd, prior, m, c


def predict(model, x):
    center, sd, prior, m, c = model
    a = c[:, :-2, :-2]
    b = c[:, -2:, :-2]
    z = (x - center[:-2]) / sd[:-2]
    w = softmax(logpdf(z, m[:, :-2], a) + np.log(prior), axis=1)
    W = b @ np.linalg.inv(a)
    M = m[:, -2:] + np.einsum("kij,nkj->nki", W, z[:, None] - m[:, :-2])
    cov = c[:, -2:, -2:] - W @ b.transpose(0, 2, 1)
    return (
        w,
        M * sd[-2:] + center[-2:],
        np.broadcast_to(np.sqrt(cov.diagonal(axis1=1, axis2=2)) * sd[-2:], M.shape),
    )


def moment(w, m, s):
    mu = (w[..., None] * m).sum(1, keepdims=True)
    var = (w[..., None] * (s**2 + (m - mu) ** 2)).sum(1, keepdims=True)
    return np.ones_like(w[:, :1]), mu, np.sqrt(var)


def nll(w, m, s, y):
    log = (
        np.log(w.clip(1e-300))[..., None]
        - np.log(s)
        - 0.5 * ((y[:, None] - m) / s) ** 2
    )
    return 0.5 * np.log(2 * np.pi) - logsumexp(log, axis=1)


def scale(d, t):
    return np.exp(
        np.clip(t[0] + np.maximum(0, np.log(d.clip(0.1, 5)))[:, None] * t[1], -0.7, 1.8)
    )[:, None]


def calibrate(w, m, s, y, d, shift):
    # Learn per-axis width multipliers only on cross-pump training errors.
    def objective(t):
        theta = t.reshape(2, 2)
        return nll(w, m, s * scale(d, theta), y).mean() + 0.006 * (t**2).sum()

    z = minimize(
        objective,
        np.zeros(4),
        method="L-BFGS-B",
        bounds=[(-0.7, 1.8)] * 2 + ([(0, 2)] if shift else [(0, 0)]) * 2,
    )
    if not z.success:
        raise RuntimeError(z.message)
    return z.x.reshape(2, 2)


def interval(w, m, s):
    ends = []
    for p in [0.1, 0.9]:
        a = (m - 8 * s).min(1)
        b = (m + 8 * s).max(1)
        for _ in range(30):
            u = (a + b) / 2
            c = (w[..., None] * ndtr((u[:, None] - m) / s)).sum(1)
            a, b = np.where(c < p, u, a), np.where(c < p, b, u)
        ends.append((a + b) / 2)
    return ends


def multimodal(w, m, s):
    # Count resolved local maxima above 10 percent of the highest density.
    x = np.linspace((m - 4 * s).min(1), (m + 4 * s).max(1), 241)
    p = (w[..., None] * np.exp(-0.5 * ((x[:, :, None] - m) / s) ** 2) / s).sum(2)
    peaks = (p[1:-1] > p[:-2]) & (p[1:-1] >= p[2:]) & (p[1:-1] > 0.1 * p.max(0))
    return (peaks.sum(0) > 1).mean(0).tolist()


def score(w, m, s, y):
    a, b = interval(w, m, s)
    return dict(
        nll=float(nll(w, m, s, y).mean()),
        coverage=((a <= y) & (y <= b)).mean(0).tolist(),
        width=(b - a).mean(0).tolist(),
        multi=multimodal(w, m, s),
        rmse=float(np.sqrt(((y - (w[..., None] * m).sum(1)) ** 2).sum(1).mean())),
    )


def regime_predictions(tr, rows, base=None, model=None):
    if base is None:
        base = bd.train_model(tr)
        model = rd.learn(tr, base, "Regime")
    Z = bd.encode(tr, rows, base["penalties"])
    G = rd.regime(np.concatenate([r["x"] for r in rows]))
    values = [rd.predict(base, model, z, g) for z, g in zip(Z, G)]
    M = np.stack([m for m, _, _ in values])
    S = np.sqrt(np.stack([v.diagonal(axis1=1, axis2=2).T + n for _, v, n in values]))
    return M.reshape(len(rows), 16, 4, 49, 2), S.reshape(len(rows), 16, 4, 2)


def select(pred, rows, h):
    j = LAGS.index(h)
    mu, s = pred
    valid = np.stack([r["ok"][h:] for r in rows])
    return mu[:, : 16 - h, j][valid], s[:, : 16 - h, j][np.where(valid)[:2]]


def residual_mix(mu, s, d, coeff):
    # Anchor the acoustic posterior, with progressively more probability on
    # either direction of transfer beyond the empirical novelty threshold.
    mass = np.clip(1 - 1 / d.clip(1), 0, 0.8)
    weights = np.stack([1 - mass, mass / 2, mass / 2], 1)
    centers = np.vstack([np.zeros(2), coeff[:, 0]])
    widths = np.vstack([np.ones(2), coeff[:, 1]])
    return weights, mu[:, None] + s[:, None] * centers, s[:, None] * widths


def detection(data, left, ref):
    # All test origins, no optical selection. Same test voltage on both sides.
    scores = {
        p: np.concatenate([novelty(ref, inputs(data[p, s]["x"])[0]) for s in TEST])
        for p in PUMPS
    }
    pos = scores[left]
    neg = np.concatenate([scores[p] for p in PUMPS if p != left])
    diff = pos[:, None] - neg
    return dict(
        auc=float(((diff > 0) + 0.5 * (diff == 0)).mean()),
        sensitivity=float((pos > 1).mean()),
        false_alarm=float((neg > 1).mean()),
        scores={p: r.tolist() for p, r in scores.items()},
    )


def run(root):
    data = {(p, s): load(root, p, s) for p in PUMPS for s in TRAIN + TEST}
    for p in PUMPS:
        for st in TEST:
            u = iq(root, p, st)
            data[p, st]["x"] = np.concatenate(
                [features(u[..., j : j + 4])["x"] for j in range(0, 64, 4)]
            )
    out = {}
    bases = json.loads((hi.OUT / "blood_dynamics.json").read_text())
    gates = json.loads((hi.OUT / "regime_dynamics.json").read_text())
    for left in PUMPS:
        tr = [data[p, s] for p in PUMPS if p != left for s in TRAIN]
        ref = acoustic(tr)
        fold = out[left] = dict(detection=detection(data, left, ref))
        test = [data[left, st] for st in TEST]
        forecast = regime_predictions(
            tr, test, bases[str(left)]["model"], gates[str(left)]["models"]["Regime"]
        )
        residuals = []
        for p in PUMPS:
            if p == left:
                continue
            r = [a for a in tr if a["pump"] == p]
            residuals.append(
                (r, regime_predictions([a for a in tr if a["pump"] != p], r))
            )
        for h in LAGS:
            coeff = []
            for r, pr in residuals:
                mu, s = select(pr, r, h)
                y = np.concatenate([a["y"][h:][a["ok"][h:]] for a in r])
                e = (y - mu) / s
                coeff.append([e.mean(0), e.std(0).clip(0.5, 5)])
            coeff = np.array(coeff)
            cross = []
            for p in PUMPS:
                if p == left:
                    continue
                small = [r for r in tr if r["pump"] != p]
                ref0 = acoustic(small)
                model = fit(*examples(small, h, ref0)[:2])
                x, y, d = examples([r for r in tr if r["pump"] == p], h, ref0)
                cross.append((*predict(model, x), y, d))
            cal = [
                calibrate(*map(np.concatenate, zip(*cross)), shift)
                for shift in (False, True)
            ]
            model = fit(*examples(tr, h, ref)[:2])
            windows = []
            for st in TEST:
                row = data[left, st]
                x, y, d = examples([row], h, ref)
                w, m, s = predict(model, x)
                results = dict(
                    Moment=score(*moment(w, m, s), y), Mixture=score(w, m, s, y)
                )
                for k, t in zip(TAGS[2:], cal):
                    results[k] = score(w, m, s * scale(d, t), y)
                i = TEST.index(st)
                mu, sd = select([a[i : i + 1] for a in forecast], [row], h)
                mix = residual_mix(mu, sd, d, coeff)
                results["Regime"] = score(
                    np.ones((len(mu), 1)), mu[:, None], sd[:, None], y
                )
                results["Residual"] = score(*mix, y)
                results["Matched"] = score(*moment(*mix), y)
                windows.append(
                    dict(
                        start=st,
                        n=len(y),
                        flags=int((d > 1).sum()),
                        novelty=float(d.mean()),
                        results=results,
                    )
                )
            fold[h] = dict(
                residual=coeff.tolist(),
                calibration=[t.tolist() for t in cal],
                windows=windows,
            )
            print(
                left,
                h,
                [(k, np.mean([a["results"][k]["nll"] for a in windows])) for k in TAGS],
                flush=True,
            )
    (hi.OUT / "mixture_shift.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    groups = [out[p][8]["windows"] for p in PUMPS]
    for i, (tag, c) in enumerate(
        zip(["sensitivity", "false_alarm"], ["#386895", "#bd703a"])
    ):
        ax[0].bar(
            np.arange(3) + 0.34 * (i - 0.5),
            [out[p]["detection"][tag] for p in PUMPS],
            color=c,
            width=0.33,
            label=["Excluded", "Represented"][i],
        )
    ax[0].set_ylim(0, 1.08)
    ax[0].legend(frameon=False, fontsize=8, ncol=2)
    for k, c, mark in zip(
        ["Mixture", "Global", "Shift", "Regime", "Residual"],
        ["#758195", "#ae632e", "#8f4a7c", "#355eab", "#007463"],
        "osx^D",
    ):
        for a, key in zip(ax[1:], ["coverage", "nll"]):
            a.plot(
                range(3),
                [np.mean([w["results"][k][key] for w in rows]) for rows in groups],
                color=c,
                label=k,
                marker=mark,
            )
    ax[1].axhline(0.8, color="gray", ls="--", lw=1)
    for a, title in zip(
        ax,
        [
            "A   Flagged fraction",
            "B   Coverage of 80% intervals",
            "C   NLL (nats/component)",
        ],
    ):
        a.set(xticks=range(3), xticklabels=PUMPS, xlabel="Excluded pump (V)")
        a.set_title(title, fontsize=11, loc="left")
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(hi.OUT / "mixture_shift.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
