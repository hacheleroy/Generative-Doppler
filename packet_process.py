"""Fit a spatiotemporal Gaussian process to optical contrasts given four echoes."""

from pathlib import Path
import numpy as np
import sys, json
import matplotlib.pyplot as plt
from flow_residual import (
    acquire,
    features,
    beams,
    steering,
    hilbert,
    positions,
    DT,
    SCALE,
    PUMPS,
    hi,
    displacement,
    gaussian_filter,
    packets,
    calibration,
    design,
    noise,
    K,
    helmert,
    evaluate,
)


def prepare(folder, p, start):
    im, raw, e, fs, c, fc = acquire(folder, p, start >= 384, start)
    iq, th = beams(hilbert(raw, axis=1), e, fs, c, 0)
    x, _ = features(iq, th, steering(fc, c, DT))
    im = im.astype(float)
    im -= gaussian_filter(im, (0, 3, 3))
    rows = [
        displacement(a, b)
        for packet in im.reshape(-1, 4, *im.shape[1:])
        for a, b in zip(packet, packet[1:])
    ]
    d, ok, cc = [np.stack(t).reshape((16, 3, 49) + t[0].shape[1:]) for t in zip(*rows)]
    vel = d * (SCALE / DT)
    vel[..., 1] += 0.011 * vel[..., 0]
    np.savez(folder / f"res{p}_{start}.npz", x=x[..., :20], vel=vel, ok=ok, cc=cc)
    print(p, start, ok.any(1).sum(), flush=True)


from scipy.linalg import block_diag, cho_solve, solve_triangular


def matrices(batch, cal, tag):
    # Contrasts over observed sites remove the unknown packet offset.
    basis = []
    X = []
    y = []
    e = []
    for r in batch:
        idx = np.flatnonzero(r["n"])
        h = helmert(len(idx))
        basis.append(h @ np.eye(49)[idx])
        X.append(h @ design(r["x"], cal, tag)[idx])
        y.append(h @ r["y"][idx])
        e.append((h * noise(r, cal)[idx]) @ h.T)
    return np.vstack(X), np.vstack(y), block_diag(*basis), block_diag(*e)


def spatial(rho):
    return rho * K + (1 - rho) * np.eye(49)


def temporal(phi, n):
    i = np.arange(n)
    return phi ** abs(i[:, None] - i)


def fit(blocks, cal, tag, phis):
    # Integrate regression weights with Gaussian prior precision lambda/sigma^2.
    items = [matrices(r, cal, tag) for r in blocks]
    best = np.inf
    n = len(blocks[0])
    for phi in phis:
        for rho in [0.25, 0.75, 0.95]:
            base = np.kron(temporal(phi, n), spatial(rho))
            projected = [(np.c_[x, y], h @ base @ h.T, e) for x, y, h, e in items]
            for sigma in [8, 14, 22, 32]:
                gram = 0
                logdet = 0.0
                for xy, c, e in projected:
                    L = np.linalg.cholesky(sigma**2 * c + e)
                    z = solve_triangular(L, xy, lower=True)
                    gram += z.T @ z
                    logdet += 2 * np.log(L.diagonal()).sum()
                A, B = gram[:-2, :-2], gram[:-2, -2:]
                for reg in [10, 100, 1000, 10000]:
                    prior = reg / sigma**2
                    L = np.linalg.cholesky(A + np.eye(len(A)) * prior)
                    coef = cho_solve((L, True), B)
                    obj = (
                        logdet
                        + 2 * np.log(L.diagonal()).sum()
                        - len(L) * np.log(prior)
                        + 0.5 * np.trace(gram[-2:, -2:] - B.T @ coef)
                    )
                    if obj < best:
                        best = obj
                        params = dict(
                            phi=phi, rho=rho, sigma=sigma, reg=reg, objective=float(obj)
                        )
                        solution = (params, coef, cho_solve((L, True), np.eye(len(A))))
    return solution


def single(x, cal, tag, solution):
    # The test API accepts exactly one precomputed four-echo field.
    if x.shape != (49, 20):
        raise ValueError("Expected one packet of 49 sites")
    par, coef, V = solution
    f = design(x, cal, tag)
    return f @ coef, par["sigma"] ** 2 * spatial(par["rho"]) + f @ V @ f.T


def draw(x, cal, tag, solution, num, rng):
    mean, cov = single(x, cal, tag, solution)
    y = mean + np.linalg.cholesky(cov) @ rng.standard_normal((num, 49, 2))
    return y - y.mean(1, keepdims=True)


def score(data, cal, tag, solution, shift=0):
    nll = ndim = count = hit = err = 0
    packet = []
    for j, r in enumerate(data):
        mean, cov = single(data[(j + shift) % len(data)]["x"], cal, tag, solution)
        ids = np.flatnonzero(r["n"])
        if len(ids) < 2:
            continue
        h = helmert(len(ids))
        y = h @ (r["y"] - mean)[ids]
        C = h @ (cov + np.diag(noise(r, cal)))[np.ix_(ids, ids)] @ h.T
        L = np.linalg.cholesky(C)
        nll += (
            len(y) * np.log(2 * np.pi)
            + 2 * np.log(L.diagonal()).sum()
            + 0.5 * (solve_triangular(L, y, lower=True) ** 2).sum()
        )
        ndim += y.size
        hit += np.sum(
            abs(h.T @ y) <= 1.281551566 * np.sqrt(np.diag(h.T @ C @ h))[:, None]
        )
        count += len(ids)
        err += (y * y).sum()
        packet.append(float((y * y).sum() / len(ids)))
    return dict(
        count=count,
        rmse=float(np.sqrt(err / count)),
        nll=float(nll / ndim),
        coverage=float(hit / (2 * count)),
        mse=packet,
    )


def train(data, pumps):
    pool = [
        data[p, s][i : i + 4] for p in pumps for s in [0, 64] for i in range(0, 16, 4)
    ]
    cal = calibration(sum(pool, []))
    rng = np.random.default_rng(591)
    shuffled = []
    for p in pumps:
        q = data[p, 0] + data[p, 64]
        perm = rng.permutation(len(q))
        shuffled.extend([[q[i] for i in a] for a in perm.reshape(-1, 4)])
    models = {}
    for name in ["Flat", "Space", "IID", "Joint", "Shuffled"]:
        tag = name if name in ["Flat", "Space"] else "Local"
        models[name] = (
            tag,
            fit(
                shuffled if name == "Shuffled" else pool,
                cal,
                tag,
                [0.0] if name == "IID" else [0.0, 0.5, 0.9, 0.98],
            ),
        )
    return cal, models


def run(folder):
    data = {
        (p, s): packets(dict(np.load(folder / f"res{p}_{s}.npz")))
        for p in PUMPS
        for s in [0, 64, 256, 384, 512]
    }
    out = {}
    for left in [None] + PUMPS:
        cal, models = train(data, [p for p in PUMPS if p != left])
        print("fit", left, {k: v[1][0] for k, v in models.items()}, flush=True)
        sub = out.setdefault("Represented" if left is None else "Excluded", {})
        for p in (PUMPS if left is None else [left]):
            sub[p] = {}
            for name, (tag, solution) in models.items():
                a = sub[p][name] = dict(params=solution[0])
                for s in [256, 384, 512]:
                    a[s] = score(data[p, s], cal, tag, solution)
                if name == "Joint":
                    a["shifted"] = score(data[p, 384], cal, tag, solution, 8)
                    samples = draw(
                        data[p, 384][0]["x"],
                        cal,
                        tag,
                        solution,
                        256,
                        np.random.default_rng(p),
                    )
                    a["field_sd"] = samples.std(0).tolist()
    (hi.OUT / "packet_process.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for a, (split, r), title in zip(
        ax[:2], out.items(), ["A   Represented pump", "B   Excluded pump"]
    ):
        for k, m, c in zip(
            r[80], "o^v+s", ["#65737e", "#a86545", "#36599a", "#007968", "#965079"]
        ):
            a.plot(
                PUMPS, [r[p][k][384]["rmse"] for p in PUMPS], marker=m, color=c, label=k
            )
        a.set(
            xticks=PUMPS, xlabel="Pump voltage (V)", ylabel="Centred vector RMSE (mm/s)"
        )
        a.set_title(title, loc="left", weight="bold", fontsize=11)
    for (name, r), c, m in zip(out.items(), ["#007968", "#965079"], "os"):
        ax[2].plot(
            PUMPS,
            [r[p]["Joint"][384]["coverage"] * 100 for p in PUMPS],
            marker=m,
            color=c,
            label=name,
        )
    ax[2].axhline(80, ls="--", color="#65737e")
    ax[2].set(
        xticks=PUMPS, xlabel="Pump voltage (V)", ylabel="Coverage (%)", ylim=(0, 103)
    )
    ax[2].legend(frameon=False, loc="lower left")
    ax[2].set_title(
        "C   Joint model, 80% intervals", loc="left", weight="bold", fontsize=11
    )
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(hi.OUT / "packet_process.png", dpi=165)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--prepare" in sys.argv:
        for p in PUMPS:
            for s in [64, 384, 512]:
                prepare(folder, p, s)
    run(folder)
