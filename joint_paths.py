"""Joint four-echo forecasts for a site's two optical velocities at four times."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.special import gammaln
from scipy.stats import chi2, f
import matplotlib.pyplot as plt
import regime_dynamics as rd
from blood_dynamics import LAGS, PUMPS, TEST, TRAIN, hi

bd = rd.bd
DF = 6
TAGS = ["Regime", "Diagonal", "Student", "Calibrated"]


def predict(train, rows, base, model):
    # No future echo, camera mask, or pump identifier in the observation interface.
    obs = [dict(x=r["x"][:8], l=None) for r in rows]
    Z = bd.encode(train, obs, base["penalties"])
    G = rd.regime(np.concatenate([r["x"] for r in obs]))
    for z, g in zip(Z, G):
        mu, V, n = rd.predict(base, model, z, g)
        C = np.zeros((8, 8))
        for j in range(2):
            C[j::2, j::2] = V[j] + n[j] * np.eye(4)
        yield mu.transpose(1, 0, 2).reshape(49, 8), C


def paths(train, rows, base, model):
    gen = predict(train, rows, base, model)
    for r in rows:
        mask = r["ok"][np.arange(8)[:, None] + LAGS].transpose(0, 2, 1)
        keep = mask.sum(-1) >= 2
        y = (
            r["y"][np.arange(8)[:, None] + LAGS]
            .transpose(0, 2, 1, 3)[keep]
            .reshape(-1, 8)
        )
        m, c = map(np.stack, zip(*(next(gen) for i in range(8))))
        yield y - m[keep], c[np.where(keep)[0]], np.repeat(mask[keep], 2, axis=1)


def radius(e, C):
    z = np.linalg.solve(np.linalg.cholesky(C), e[..., None])[..., 0]
    return (z * z).sum(-1)


def fit(errors):
    # Equal weight for each direction of pump transfer, Student scatter about zero.
    S = np.eye(8)
    for _ in range(40):
        A = []
        for e in errors:
            w = (DF + 8) / (DF + radius(e, S))
            A.append((e.T * w) @ e / len(e))
        S = 0.95 * np.mean(A, axis=0) + 0.05 * np.eye(8)
    return S


def calibrate(train):
    # Pool residuals after transfer between the two available pumps.
    shapes = []
    cal = []
    for p in sorted({r["pump"] for r in train}):
        tr = [r for r in train if r["pump"] != p]
        val = [r for r in train if r["pump"] == p]
        base = bd.train_model(tr)
        model = rd.learn(tr, base, "Regime")
        a = []
        b = []
        for r, (e, C, mask) in zip(val, paths(tr, val, base, model)):
            ok = mask.all(1)
            z = e[ok] / np.sqrt(C[ok].diagonal(axis1=1, axis2=2))
            (a if r["start"] in TRAIN[:3] else b).append(z)
        shapes.append(np.concatenate(a))
        cal.append(np.concatenate(b))
    S = fit(shapes)
    # Match the 80th percentile of the equal-direction empirical radial law.
    d = np.concatenate([radius(e, S) for e in cal])
    w = np.concatenate([np.full(len(e), 0.5 / len(e)) for e in cal])
    idx = np.argsort(d)
    scale = d[idx[np.searchsorted(w[idx].cumsum(), 0.8)]] / (8 * f.ppf(0.8, 8, DF))
    return dict(
        S=S.tolist(),
        scale=float(scale),
        nshape=list(map(len, shapes)),
        ncal=list(map(len, cal)),
    )


def scatter(C, fit, tag):
    if tag == "Regime":
        return C
    S = np.array(fit["S"])
    if tag == "Diagonal":
        S = np.diag(S.diagonal())
    std = np.sqrt(C.diagonal(axis1=-2, axis2=-1))
    return (
        S
        * std[..., None]
        * std[..., None, :]
        * (fit["scale"] if tag == "Calibrated" else 1.0)
    )


def draw(C, rng, student, n=128):
    z = rng.normal(size=(n, len(C), 8))
    if student:
        z *= np.sqrt(DF / rng.chisquare(DF, size=(n, len(C), 1)))
    return np.einsum("bij,nbj->nbi", np.linalg.cholesky(C), z)


def evaluate(e, C, mask, student):
    # Exact likelihood of the observed subvector via identity padding.
    k = mask.sum(1)
    C = np.where(mask[:, :, None] & mask[:, None, :], C, 0.0) + np.eye(8) * (
        ~mask[:, None, :]
    )
    e = np.where(mask, e, 0.0)
    d = radius(e, C)
    v = np.linalg.slogdet(C)[1]
    if student:
        loss = (
            gammaln(DF / 2)
            - gammaln((DF + k) / 2)
            + 0.5 * (v + k * np.log(np.pi * DF) + (DF + k) * np.log1p(d / DF))
        )
        pit = f.cdf(d / k, k, DF)
    else:
        loss = 0.5 * (v + k * np.log(2 * np.pi) + d)
        pit = chi2.cdf(d, k)
    rng = np.random.default_rng(8159)
    a, b = draw(C, rng, student), draw(C, rng, student)
    norm = lambda z: np.sqrt((z * z * mask).sum(-1) / (k / 2))
    es = norm(a - e) - 0.5 * norm(a - b)
    full = k == 8
    return dict(
        n=len(k),
        complete=int(full.sum()),
        hits=int((pit[full] <= 0.8).sum()),
        nll=float(np.mean(loss / k)),
        energy=float(es.mean()),
        coverage=[float(np.mean(pit <= q)) for q in [0.5, 0.8, 0.95]],
        log_volume_term=float((0.5 * v / k).mean()),
    )


def run(root):
    data = {(p, s): bd.load(root, p, s) for p in PUMPS for s in TRAIN + TEST}
    bases = json.loads((hi.OUT / "blood_dynamics.json").read_text())
    gates = json.loads((hi.OUT / "regime_dynamics.json").read_text())
    out = {}
    for left in PUMPS:
        tr = [data[p, s] for p in PUMPS if p != left for s in TRAIN]
        test = [data[left, s] for s in TEST]
        model = calibrate(tr)
        windows = []
        for row, (e, C, mask) in zip(
            test,
            paths(
                tr,
                test,
                bases[str(left)]["model"],
                gates[str(left)]["models"]["Regime"],
            ),
        ):
            scores = {
                tag: evaluate(e, scatter(C, model, tag), mask, tag != "Regime")
                for tag in TAGS
            }
            windows.append(dict(start=row["start"], scores=scores))
        out[left] = dict(model=model, windows=windows)
        print(left, model["scale"], model["ncal"], flush=True)
    (hi.OUT / "joint_paths.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for tag, c in zip(TAGS, ["#42649e", "#8878ad", "#bf6431", "#007b69"]):
        rows = [[r["scores"][tag] for r in out[p]["windows"]] for p in PUMPS]
        ax[0].plot(
            PUMPS,
            [np.mean([r["nll"] for r in u]) for u in rows],
            "o-",
            label=tag,
            color=c,
        )
        ax[1].plot(
            PUMPS, [np.mean([r["coverage"][1] for r in u]) for u in rows], "o-", color=c
        )
        ax[2].plot(
            PUMPS, [np.mean([r["energy"] for r in u]) for u in rows], "o-", color=c
        )
    ax[1].axhline(0.8, color=".3", ls="--", lw=1)
    for a, title in zip(
        ax,
        [
            "A   Joint NLL (nats/component)",
            "B   Coverage of 80% ellipsoids",
            "C   Path energy (mm/s)",
        ],
    ):
        a.set(xticks=PUMPS, xlabel="Excluded pump (V)")
        a.set_title(title, fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(hi.OUT / "joint_paths.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
