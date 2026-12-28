"""Cross-acquisition inference of local tissue motion and vector blood flow."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.special import logsumexp, softmax
import matplotlib.pyplot as plt
from local_mix import references, OUT

KEYS = ["Acq0", "Acq1"]
COARSE = "--coarse" in sys.argv
SINGLE = "--single" in sys.argv
T = np.linspace(-0.024, 0.024, 5) if COARSE else np.linspace(-0.003, 0.003, 7)
V = np.stack(
    np.meshgrid(np.linspace(-1.2, 1.2, 13), np.linspace(-0.18, 0.18, 7)), -1
).reshape(-1, 2)
R = np.array([0.003, 0.06, 0.65]) if COARSE else np.array([5e-6, 1e-4, 0.003, 0.06])
CENTER = np.arange(625).reshape(25, 25)[1:-1, 1:-1].ravel()
METHODS = ["Static", "Pixel", "Tissue", "Shared", "Learned"]


def kernels(G):
    # Two receive views per transmit angle. Conditional on velocities, complex
    # tissue and blood are independent AR processes per view with common power ratio.
    lag = np.arange(5)[:, None] - np.arange(5)

    def cov(angle, rho):
        return rho ** abs(lag) * np.exp(1j * angle[..., None, None] * lag)

    tissue = cov(T[:, None, None, None] * G[:, 1], 0.9998 if COARSE else 0.999999)
    blood = cov((V @ G.T)[None, :, None, :], 0.93) * R[None, None, :, None, None, None]
    K = tissue + blood + (0.002 if COARSE else 0.000002) * np.eye(5)
    A = K[..., :4, :4]
    inv = np.linalg.inv(A)
    ld = np.linalg.slogdet(A)[1].sum(-1)
    w = K[..., 4:5, :4] @ inv
    b = blood[..., :4, :4] @ inv
    return inv, ld, w, b


def evidence(x, bank):
    # Marginalize an unknown positive scale for each view with dS/S.
    inv, ld, _, _ = bank
    assert x.shape[1:] == (inv.shape[-3], 4)
    q = np.zeros((len(x), ld.size))
    for j in range(x.shape[1]):
        z = x[:, j]
        outer = (z.conj()[:, :, None] * z[:, None, :]).reshape(len(x), 16)
        e = (outer @ inv[..., j, :, :].reshape(-1, 16).T).real
        q -= 4 * np.log(e.clip(1e-20))
    return q.reshape(len(x), *ld.shape) - ld


def neighborhood(u):
    v = u.reshape(25, 25, *u.shape[1:])
    return sum(v[i : i + 23, j : j + 23] for i in range(3) for j in range(3)).reshape(
        529, *u.shape[1:]
    )


def training(y, bank):
    ids = np.arange(625).reshape(25, 25)[1:-1:3, 1:-1:3].ravel()
    ll = np.concatenate([evidence(y[ids, :, j : j + 4], bank) for j in range(0, 96, 4)])
    ll = logsumexp(ll, axis=-1) - np.log(len(R))
    p = np.ones((len(T), len(V))) / (len(T) * len(V))
    for _ in range(12):
        counts = softmax(ll + np.log(p), axis=(1, 2)).sum(0)
        # One pseudo-observation spread uniformly across states, plus 2% floor.
        p = 0.98 * (counts + 1 / p.size) / (len(ll) + 1) + 0.02 / p.size
    return p


def weights(ll, prior, name):
    # Sum out each site's power ratio before pooling. In Tissue only the
    # wall velocity is common to the patch. In Shared both velocities are common.
    local = logsumexp(ll, -1) - np.log(len(R))
    if name == "Tissue":
        tissue = logsumexp(local, axis=2) - np.log(len(V))
        score = local[CENTER] + (neighborhood(tissue) - tissue[CENTER])[:, :, None]
    elif name in ["Static", "Shared", "Learned"]:
        score = neighborhood(local)
        if name == "Static":
            score[:, T != 0] = -np.inf
        if name == "Learned":
            score += np.log(prior)
    else:
        assert name == "Pixel"
        score = local[CENTER]
    p = softmax(score, axis=(1, 2))
    return p[..., None] * softmax(ll[CENTER], axis=-1)


def sample_blood(x, bank, prior, site, n, rng):
    # Draw a shared velocity state and a central power ratio, then sample
    # the exact conditional complex Gaussian after an inverse-gamma scale draw.
    p = weights(evidence(x, bank), prior, "Learned")[site]
    j = rng.choice(p.size, size=n, p=p.ravel() / p.sum())
    tid, vid, _ = np.unravel_index(j, p.shape)
    obs = x[CENTER[site]]
    inv = bank[0].reshape(-1, len(obs), 4, 4)[j]
    F = bank[3].reshape(-1, len(obs), 4, 4)[j]
    S = F @ np.linalg.inv(inv)
    cov = S - F @ S
    cov = (cov + cov.conj().swapaxes(-1, -2)) * 0.5
    scale = (obs.conj()[None, :, None, :] @ inv @ obs[None, :, :, None])[
        ..., 0, 0
    ].real / rng.gamma(4, size=(n, len(obs)))
    noise = (
        rng.normal(size=(n, len(obs), 4)) + 1j * rng.normal(size=(n, len(obs), 4))
    ) / np.sqrt(2)
    mean = (F @ obs[None, :, :, None])[..., 0]
    b = (
        mean
        + np.sqrt(scale)[..., None]
        * (np.linalg.cholesky(cov) @ noise[..., None])[..., 0]
    )
    return T[tid], V[vid], b


def infer(x, bank, prior):
    ll = evidence(x, bank)
    y = x[CENTER]
    estimates = {}
    for name in METHODS:
        p = weights(ll, prior, name)
        v = p.sum((1, 3)) @ V
        tissue = p.sum((2, 3)) @ T
        w = p.reshape(len(y), -1)
        forecast = (w @ bank[2].reshape(w.shape[1], -1)).reshape(y.shape)
        estimates[name] = (v, (forecast * y).sum(-1), tissue)
        if name == "Learned":
            filt = (w @ bank[3].reshape(w.shape[1], -1)).reshape(*y.shape, 4)
            blood = (filt @ y[..., None])[..., 0]
    return estimates, blood


def run(folder):
    data = {k: np.load(folder / (k + "beams.npz")) for k in KEYS}
    views = slice(0, 2) if SINGLE else slice(None)
    bank = {k: kernels(data[k]["matrix"][views]) for k in KEYS}
    priors = {k: training(data[k]["y"][:, views], bank[k]) for k in KEYS}
    baseline = json.loads((OUT / "local_mix.json").read_text())["waterloo"]
    rows = []
    for i, k in enumerate(KEYS):
        print(k, flush=True)
        other = KEYS[1 - i]
        y = data[k]["y"][:, views]
        ref = references(folder, k)
        for j, r in enumerate(ref):
            first = j * 4
            x = y[:, :, first : first + 4]
            est, blood = infer(x, bank[k], priors[other])
            mask = r[:, 2] >= np.quantile(r[:, 2], 0.85)
            old = next(a for a in baseline if a["file"] == k and a["frame"] == first)

            def score(idx, group):
                e = {
                    name: float(np.sqrt(np.mean(np.sum((v[idx] - r[idx, :2]) ** 2, 1))))
                    for name, (v, _, _) in est.items()
                }
                for name in (["Zero"] if SINGLE else ["Patch", "Pool", "Zero"]):
                    e[name] = old[group][name]
                return e

            row = dict(
                file=k,
                frame=first,
                high=score(mask, "high"),
                all=score(slice(None), "all"),
                wall_rms=float(np.sqrt(np.mean(est["Learned"][2] ** 2))),
                blood_ratio=float(
                    np.mean(abs(blood) ** 2) / np.mean(abs(x[CENTER]) ** 2)
                ),
            )
            if first + 4 < 96:
                target = y[CENTER, :, first + 4]
                scale = np.linalg.norm(target - x[CENTER, :, -1])
                row["next"] = {
                    name: float(np.linalg.norm(pred - target) / scale)
                    for name, (_, pred, _) in est.items()
                }
            rows.append(row)
    save(rows, priors)


def save(rows, priors):
    summary = {}
    for k in KEYS:
        records = [r for r in rows if r["file"] == k]
        summary[k] = {
            g: {
                tag: np.mean([r[g][tag] for r in records if g in r])
                for tag in records[0][g]
            }
            for g in ["high", "all", "next"]
        }
    record = dict(
        summary=summary, rows=rows, training={k: p.tolist() for k, p in priors.items()}
    )
    if SINGLE or COARSE:
        name = "single41.json" if SINGLE else "coarse41.json"
        (OUT / name).write_text(json.dumps(record, allow_nan=False))
        return
    combine(record)


def combine(record):
    for name in ["single", "coarse"]:
        record[name] = json.loads((OUT / (name + "41.json")).read_text())
    (OUT / "hierarchical_iq.json").write_text(json.dumps(record, allow_nan=False))
    summary = record["summary"]
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    for a, g in zip(ax, ["high", "all", "next"]):
        methods = (["Pool", "Patch"] if g != "next" else []) + METHODS + ["One Tx"]
        for i, k in enumerate(KEYS):
            a.barh(
                np.arange(len(methods)) + 0.37 * (i - 0.5),
                [
                    (
                        summary[k][g][m]
                        if m != "One Tx"
                        else record["single"]["summary"][k][g]["Learned"]
                    )
                    for m in methods
                ],
                0.36,
                label=k,
                color=["#34597b", "#008375"][i],
            )
        a.set(
            yticks=range(len(methods)),
            yticklabels=methods,
            xlabel="RMSE (m/s)" if g != "next" else "Error relative to persistence",
        )
        a.invert_yaxis()
    ax[2].axvline(1, ls=":", color="#a4643c")
    for a, title in zip(ax, ["A   High power", "B   All sites", "C   Fifth echo"]):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.tick_params(labelsize=9)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False
    )
    fig.savefig(OUT / "hierarchical_iq.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
