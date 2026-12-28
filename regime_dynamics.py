"""Nonstationary velocity transitions driven by the initial four-echo decorrelation."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
import matplotlib.pyplot as plt
import blood_dynamics as bd
from blood_dynamics import LAGS, PUMPS, TEST, TRAIN, hi

TAGS = ["Static", "Learned", "Clock", "Shuffle", "Gate", "Regime"]


def regime(x):
    # First-lag normalized coherence magnitude across 49 sites and two views.
    if x.shape[-2] != 49 or x.shape[-1] < 11:
        raise ValueError("features")
    return 1 - x[..., 9:11].mean((-1, -2))


def basis(g, t):
    # Extrapolation limited to two training standard deviations.
    g = np.clip(g, -2.0, 2.0)
    t = t / 7.0
    return np.stack(np.broadcast_arrays(1.0, t, g, t * g), -1)


def params(theta, F):
    # Persistence is in (0,1), and process variance is strictly positive.
    from scipy.special import expit

    a, b, c = (F @ theta.reshape(3, 4).T).T
    return expit(a), b, c


def loss(theta, F, x, y):
    a, b, c = params(theta, F)
    r = a * x + b - y
    v = r * r * np.exp(-c)
    penalty = np.array(
        [
            [0.0002, 0.004, 0.004, 0.01],
            [0.001, 0.01, 0.01, 0.02],
            [0.0002, 0.004, 0.004, 0.01],
        ]
    ).flatten()
    value = 0.5 * np.mean(c + v) + 0.5 * np.dot(penalty, theta**2)
    d = r * np.exp(-c)
    grad = np.stack([d * x * a * (1 - a), d, 0.5 * (1 - v)]) @ F / len(y)
    return value, grad.flatten() + penalty * theta


def learn(rows, base, tag):
    g = np.stack([regime(r["x"]) for r in rows])
    center, sd = g.mean(), max(0.01, g.std())
    g = (g - center) / sd
    if tag == "Clock":
        g = np.zeros_like(g)
    if tag == "Shuffle":
        g = np.random.default_rng(814).permutation(g.flatten()).reshape(g.shape)
    m = np.asarray(base["mean"])
    scale = np.sqrt([bd.kernel(p, 0) for p in base["params"]])
    y = (np.stack([r["y"] for r in rows]) - m) / scale
    mask = np.stack([r["ok"] for r in rows])
    features = []
    X = []
    Y = []
    # Only use origins with room for all eight future transitions.
    for h in range(8):
        ok = mask[:, h : h + 8] & mask[:, h + 1 : h + 9]
        features.append(
            basis(
                np.broadcast_to(g[:, :8, None], ok.shape)[ok], 0 if tag == "Gate" else h
            )
        )
        X.append(y[:, h : h + 8][ok])
        Y.append(y[:, h + 1 : h + 9][ok])
    F, x, y = map(np.concatenate, (features, X, Y))
    weights = []
    for i in range(2):
        result = minimize(
            loss,
            np.zeros(12),
            args=(F, x[:, i], y[:, i]),
            method="L-BFGS-B",
            jac=True,
            bounds=[(-6, 6)] * 12,
            options=dict(ftol=1.0e-11),
        )
        if not result.success:
            raise RuntimeError(result.message)
        weights.append(result.x.tolist())
    return dict(
        center=float(center),
        sd=float(sd),
        scale=scale.tolist(),
        weights=weights,
        pairs=len(X[0]),
        total=len(x),
    )


def predict(base, model, z, g):
    mu, C, noise = bd.conditional(base, z, [0], "Learned")
    m = np.asarray(base["mean"])
    F = basis((g - model["center"]) / model["sd"], np.arange(8))
    M = np.zeros((9, 49, 2))
    M[0] = mu[0]
    cov = np.zeros((2, 9, 9))
    for i, w in enumerate(model["weights"]):
        a, b, c = params(np.asarray(w), F)
        s = model["scale"][i]
        cov[i, 0, 0] = C[i, 0, 0]
        for j in range(8):
            M[j + 1, :, i] = m[:, i] + a[j] * (M[j, :, i] - m[:, i]) + s * b[j]
            cov[i, j + 1, : j + 1] = cov[i, : j + 1, j + 1] = a[j] * cov[i, j, : j + 1]
            cov[i, j + 1, j + 1] = a[j] ** 2 * cov[i, j, j] + s**2 * np.exp(c[j])
    return M[LAGS], cov[:, LAGS][:, :, LAGS], noise


def energy(values, row):
    idx = np.arange(8)[:, None] + np.array(LAGS)
    valid = row["ok"][idx].transpose(0, 2, 1)
    keep = valid.sum(-1) >= 2
    mask = valid[keep]
    Y = row["y"][idx].transpose(0, 2, 1, 3)[keep]
    pred = np.stack([m for m, _, _ in values[:8]]).transpose(0, 2, 1, 3)[keep]
    cov = np.stack([C + noise[:, None, None] * np.eye(4) for _, C, noise in values[:8]])
    L = np.linalg.cholesky(cov)[np.where(keep)[0]]

    def norm(x):
        return np.sqrt((np.square(x).sum(-1) * mask).sum(-1) / mask.sum(-1))

    rng = np.random.default_rng(8159)

    def draw():
        return np.einsum("sahj,dsja->dsha", L, rng.normal(size=(128, *Y.shape)))

    a, b = draw(), draw()
    return dict(
        n=int(keep.sum()), score=float((norm(a + pred - Y) - 0.5 * norm(a - b)).mean())
    )


def score(values, row):
    out = dict(joint=energy(values, row))
    for j, h in enumerate(LAGS):
        part = values[: 16 - h]
        ok = row["ok"][h:]
        err = (np.stack([m[j] for m, _, _ in part]) - row["y"][h:])[ok]
        var = np.stack([C[:, j, j] + noise for _, C, noise in part])[np.where(ok)[0]]
        out[h] = dict(
            n=len(err),
            rmse=float(np.sqrt((err**2).sum(1).mean())),
            nll=float(0.5 * np.mean(np.log(2 * np.pi * var) + err**2 / var)),
            coverage=np.mean(abs(err) < 1.281551566 * np.sqrt(var), axis=0).tolist(),
        )
    return out


def run(root):
    previous = json.loads((hi.OUT / "blood_dynamics.json").read_text())
    data = {(p, s): bd.load(root, p, s) for p in PUMPS for s in TRAIN + TEST}
    out = {}
    for left in [None] + PUMPS:
        label = "all" if left is None else str(left)
        base = previous[label]["model"]
        tr = [data[p, s] for p in PUMPS if p != left for s in TRAIN]
        models = {tag: learn(tr, base, tag) for tag in TAGS[2:]}
        dest = out[label] = dict(models=models, windows=[])
        for w in previous[label]["windows"]:
            p, s = w["pump"], w["start"]
            u = bd.iq(root, p, s)
            packets = [bd.features(u[..., j : j + 4]) for j in range(0, 64, 4)]
            Z = bd.encode(tr, packets, base["penalties"])
            G = regime(np.concatenate([r["x"] for r in packets]))
            results = {k: w["results"][k] for k in TAGS[:2]}
            for tag, model in models.items():
                values = [predict(base, model, z, g) for z, g in zip(Z, G)]
                results[tag] = score(values, data[p, s])
            dest["windows"].append(
                dict(pump=p, start=s, decorrelation=G.tolist(), results=results)
            )
        print(
            label,
            [
                np.mean([w["results"][k]["joint"]["score"] for w in dest["windows"]])
                for k in TAGS
            ],
            flush=True,
        )
    (hi.OUT / "regime_dynamics.json").write_text(json.dumps(out, allow_nan=False))
    plot(json.loads(json.dumps(out)))


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    model = out["all"]["models"]["Regime"]
    for g, c in zip([-0.99, 0, 0.99], ["#436db2", "#00776b", "#b66025"]):
        a, b, _ = params(np.asarray(model["weights"][0]), basis(g, np.arange(8)))
        ax[0].plot(
            np.arange(1, 9) * 16,
            b * model["scale"][0],
            color=c,
            label=f'{model["center"]+g*model["sd"]:.2f}',
        )
    ax[0].legend(
        loc="upper left",
        bbox_to_anchor=(0, 0.87),
        title="Decorrelation",
        fontsize=8,
        title_fontsize=8,
        frameon=False,
    )
    ax[0].set(xlabel="Horizon (ms)", ylabel="Lateral drift per step (mm/s)")
    for k, c in zip(
        TAGS, ["#805235", "#738397", "#385bad", "#a24876", "#e69036", "#007669"]
    ):
        for a, key in zip(ax[1:], ["8", "joint"]):
            a.plot(
                PUMPS,
                [
                    np.mean(
                        [
                            w["results"][k][key]["rmse" if key == "8" else "score"]
                            - w["results"]["Static"][key][
                                "rmse" if key == "8" else "score"
                            ]
                            for w in out[str(p)]["windows"]
                        ]
                    )
                    for p in PUMPS
                ],
                marker="o" if k != "Gate" else "x",
                ls="--" if k == "Gate" else "-",
                color=c,
                label=k,
            )
            a.set(xticks=PUMPS, xlabel="Excluded pump (V)")
    for a, title in zip(
        ax,
        [
            "A   Learned transitions",
            "B   ΔRMSE at 128 ms (mm/s)",
            "C   ΔPath energy (mm/s)",
        ],
    ):
        a.set_title(title, fontsize=11, loc="left")
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=6,
        frameon=False,
    )
    fig.savefig(hi.OUT / "regime_dynamics.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
