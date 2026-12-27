"""Joint complex tissue and flow draws given four echoes, with a no-flow atom."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, softmax
from scipy.stats import rankdata
from generative import OUT, complex_noise
from short_transfer import tubes
import matplotlib.pyplot as plt

N = 16
PHASE = np.arange(-8, 9) * np.pi / 8.5
POWER = [0.001, 0.004, 0.016, 0.064, 0.256, 0.64, 0.95]
LAG = np.subtract.outer(np.arange(N), np.arange(N))


def packets(q, mask, starts):
    return np.concatenate([q[mask][:, j : j + N].astype(complex) for j in starts])


def read(cache):
    train = []
    test = {}
    for start in [0, 16000, 18000]:
        for k, q, m, _, _ in tubes(cache, start):
            cols = np.arange(q.shape[1])
            if start != 18000:
                train.append(packets(q, m & (cols < 44), range(0, 64, N)))
            if start != 16000:
                test[k + (" baseline" if start == 0 else " bolus")] = packets(
                    q, m & (cols >= 52), range(80, 144, N)
                )
    return train, test


def covariance(y):
    # Per-packet normalization removes nuisance gain before pooling.
    z = y / np.sqrt(np.mean(abs(y) ** 2, 1, keepdims=True).clip(min=1e-28))
    return 0.99999 * (z.T @ z.conj()) / len(y) + 1e-5 * np.eye(N)


def bank(bg):
    # Background includes instrumentation noise, learned on the baseline clip.
    params = np.array(
        [(0.0, 0.0, 0.0)]
        + [(p, w, r) for p in POWER for w in PHASE for r in [0.8, 0.98]]
    )
    p, w, r = params.T[:, :, None, None]
    B = p * r ** abs(LAG) * np.exp(1j * w * LAG)
    T = (1 - p) * bg
    return T, B, params


def loglike(Y, K):
    # Integrate common power with the same scale prior under every model.
    n = Y.shape[1]
    A = K[:, :n, :n]
    Q = (Y.conj()[:, :, None] * Y[:, None, :]).reshape(len(Y), -1)
    e = (Q @ np.linalg.inv(A).reshape(len(K), -1).T).real.clip(min=1e-28)
    return -np.linalg.slogdet(A)[1] - n * np.log(e), e


def fit(data):
    bg = np.mean([covariance(y) for y in data[: len(data) // 2]], 0)
    pooled = np.mean([covariance(y) for y in data], 0)
    T, B, params = bank(bg)
    ll = [loglike(y, T + B)[0] for y in data]
    w = np.full(len(T), 0.5 / (len(T) - 1))
    w[0] = 0.5
    init = w.copy()
    for _ in range(50):
        w = (
            0.99 * np.mean([softmax(x + np.log(w), 1).mean(0) for x in ll], 0)
            + 0.01 * init
        )
    return T, B, params, w, init, pooled


def condition(x, model):
    if x.shape[1] != 4:
        raise ValueError("Four observations required")
    T, B, params, w, _, _ = model
    K = T + B
    ll, e = loglike(x, K)
    p = softmax(ll + np.log(w), 1)
    inv = np.linalg.inv(K[:, :4, :4])

    def mean(C):
        return np.einsum("nh,ni,hji->nj", p, x, C[:, :, :4] @ inv, optimize=True)

    return p, e, mean(T), mean(B)


def draws(x, model, rng, count=32):
    T, B, _, _, _, _ = model
    probs, e, _, _ = condition(x, model)
    ix = np.stack([rng.choice(len(T), count, p=q) for q in probs])
    scale = np.sqrt(np.take_along_axis(e, ix, axis=1) / rng.gamma(4, size=ix.shape))
    inv = np.linalg.inv((T + B)[:, :4, :4])
    result = []
    # Matheron's rule. A single innovation correction couples both latent paths.
    for C in [T, B]:
        L, U = np.linalg.eigh(C)
        root = U * np.sqrt(L.clip(min=0))[:, None, :]
        result.append(
            np.einsum("ndjk,ndk->ndj", root[ix], complex_noise(rng, (*ix.shape, N)))
            * scale[:, :, None]
        )
    residual = x[:, None, :] - sum(result)[:, :, :4]
    for y, C in zip(result, [T, B]):
        y += np.einsum("ndjk,ndk->ndj", (C[:, :, :4] @ inv)[ix], residual)
    return result


def evaluate(y, model):
    T, B, pars, w, init, pooled = model
    x = y[:, :4]
    p, _, t, b = condition(x, model)
    a = loglike(x, T + B)[0]
    z = loglike(y, T + B)[0]

    def score(prior):
        return (logsumexp(z + np.log(prior), 1) - logsumexp(a + np.log(prior), 1)) / (
            N - 4
        )

    full = score(w)
    flipped = np.r_[w[0], w[1:].reshape(len(POWER), len(PHASE), 2)[:, ::-1].ravel()]
    base = (z[:, 0] - a[:, 0]) / (N - 4)
    one = (loglike(y, pooled[None])[0] - loglike(x, pooled[None])[0])[:, 0] / (N - 4)
    # Flow probability and expected variance share use the prefix alone.
    q = 1 - p[:, 0]
    f = p @ pars[:, 0]
    tail = y[:, 4:]

    def err(pred):
        return np.linalg.norm(pred - tail) / np.linalg.norm(
            x.mean(1, keepdims=True) - tail
        )

    return (
        dict(
            count=len(x),
            gain_bg=np.mean(full - base),
            gain_over_phase_reversal=np.mean(full - score(flipped)),
            gain_uniform=np.mean(full - score(init)),
            gain_pooled=np.mean(full - one),
            fraction=f.mean(),
            detection=(q > 0.5).mean(),
            flow_probability=q.mean(),
            error_ratio=err((t + b)[:, 4:]),
        ),
        q,
    )


def hybrid(background, model, rng, power):
    # Labeled additive signal with off-grid velocity and coherence.
    t = background.copy()
    w = rng.uniform(-0.9, 0.9, len(t)) * np.pi
    r = rng.uniform(0.82, 0.97, len(t))
    a = r * np.exp(1j * w)
    b = complex_noise(rng, t.shape)
    for j in range(1, N):
        b[:, j] = a * b[:, j - 1] + np.sqrt(1 - r * r) * b[:, j]
    b *= np.sqrt(power * np.mean(abs(t) ** 2, 1, keepdims=True))
    x = (t + b)[:, :4]
    _, _, et, eb = condition(x, model)
    e = lambda d: np.linalg.norm(d) ** 2 / np.linalg.norm(b[:, :4]) ** 2
    return dict(
        signal_db=10 * np.log10(power),
        blood_nmse=e(eb[:, :4] - b[:, :4]),
        demean_nmse=e(x - x.mean(1, keepdims=True) - b[:, :4]),
        tissue_nmse=np.linalg.norm(et[:, :4] - t[:, :4]) ** 2
        / np.linalg.norm(t[:, :4]) ** 2,
    )


def auc(a, b):
    return (rankdata(np.r_[a, b])[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (
        len(a) * len(b)
    )


def main(cache):
    train, test = read(cache)
    model = fit(train)
    rng = np.random.default_rng(492)
    res = dict(
        weights=model[3].tolist(),
        components=model[2].tolist(),
        test={},
        auc={},
        hybrid={},
        other_tube={},
        train_counts=list(map(len, train)),
    )
    # Exploratory threshold from the two early baseline regions only.
    thresh = np.quantile(
        1 - condition(np.vstack(train[:2])[:, :4], model)[0][:, 0], 0.95
    )
    res["baseline_threshold"] = float(thresh)
    preds = {}
    for name, y in test.items():
        res["test"][name], preds[name] = evaluate(y, model)
        res["test"][name]["above_threshold"] = float((preds[name] > thresh).mean())
        print(name, res["test"][name], flush=True)
    for j, key in enumerate(["4 mm", "2 mm"]):
        a, b = [key + s for s in [" bolus", " baseline"]]

        other = fit([train[i] for i in [1 - j, 3 - j]])
        on, q1 = evaluate(test[a], other)
        off, q0 = evaluate(test[b], other)
        res["other_tube"][key] = dict(auc=auc(q1, q0), bolus=on, baseline=off)

        def variation(y):
            x = y[:, :4]
            return np.var(x, axis=1) / np.mean(abs(x) ** 2, axis=1)

        res["auc"][key] = dict(
            model=auc(preds[a], preds[b]),
            variation=auc(variation(test[a]), variation(test[b])),
        )
        res["hybrid"][key] = [
            hybrid(test[b], model, rng, p) for p in [0.001, 0.01, 0.1, 1]
        ]
    print(res["auc"], res["hybrid"], flush=True)
    plot(res, test, model, rng)
    (OUT / "latent_flow.json").write_text(
        json.dumps(res, allow_nan=False, indent=1) + "\n"
    )


def plot(res, test, model, rng):
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.8), layout="constrained")
    c = ["#304f75", "#008577", "#bf733a"]
    for j, key in enumerate(["4 mm", "2 mm"]):
        y = [res["test"][key + s]["detection"] for s in [" baseline", " bolus"]]
        ax[0].bar(
            np.arange(2) + (j - 0.5) * 0.32,
            np.array(y) * 100,
            0.3,
            label=key,
            color=c[j],
        )
        row = res["hybrid"][key]
        for name, style, tag in [
            ("blood_nmse", "-", "Joint"),
            ("demean_nmse", "--", "Demean"),
        ]:
            ax[1].plot(
                [-30, -20, -10, 0],
                [q[name] for q in row],
                style + "o",
                color=c[j],
                ms=4,
                label=key + " " + tag,
            )
    ax[0].set(
        xticks=[0, 1],
        xticklabels=["Baseline", "Bolus"],
        ylabel="Probability above 0.5 (% of packets)",
        ylim=(0, 108),
    )
    ax[1].set_ylim(top=1.25)
    ax[1].axhline(1, color="gray", lw=1)
    ax[1].set(xlabel="Added power / background (dB)", ylabel="Flow NMSE", yscale="log")
    y = test["4 mm bolus"][0:1]
    t, b = draws(y[:, :4], model, rng, 512)
    scale = np.mean(abs(y[:, :4]) ** 2) ** 0.5
    for j, (z, name) in enumerate([(t, "Tissue + noise"), (b, "Flow")]):
        q = z[0].real / scale
        ax[2].plot(q.mean(0), color=c[j], label=name)
        ax[2].fill_between(
            range(N), *np.quantile(q, [0.05, 0.95], 0), color=c[j], alpha=0.19
        )
    ax[2].axvline(3.5, color="gray", ls=":")
    ax[2].set(xlabel="Echo index", ylabel="Real IQ / input RMS")
    for a, title in zip(
        ax,
        [
            "A   Experimental clips",
            "B   Known additive signal",
            "C   Joint draws, 4 mm tube",
        ],
    ):
        a.set_title(title, weight="bold", loc="left", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
        if a is ax[1]:
            a.legend(
                frameon=False,
                fontsize=7,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                ncol=2,
            )
        else:
            a.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "latent_flow.png", dpi=165)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
