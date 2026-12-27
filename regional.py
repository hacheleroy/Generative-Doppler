"""Cross-fit the gain from signed velocity-spectrum coupling using four echoes."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
from directional import packet, signal, fit, OUT


def observed(a):
    assert a.shape[1:] == (4, 4)
    q = a - a.mean(-1, keepdims=True)
    power = np.mean(abs(q) ** 2, (1, 2))
    total = np.mean(abs(a) ** 2, (1, 2))
    lag = (q[:, :, 1:] * q[:, :, :-1].conj()).sum(-1)
    r = lag / np.sqrt(
        (abs(q[:, :, 1:]) ** 2).sum(-1) * (abs(q[:, :, :-1]) ** 2).sum(-1)
    ).clip(min=1e-18)
    coherence = abs(r).mean(1)
    return np.column_stack(
        [
            np.log(power.clip(min=1e-18)),
            np.log((power / total.clip(min=1e-18)).clip(min=1e-15)),
            coherence,
            abs(r.mean(1)),
            r.real.mean(1),
            r.imag.std(1),
        ]
    )


def block(y, g, j, mask):
    return (*packet(y, g, j, mask, True), observed(y[mask, :, j : j + 4]))


def stack(a, b):
    return tuple(np.vstack([x, y]) for x, y in zip(a, b))


def design(x):
    u, s = x.mean(0), x.std(0).clip(min=1e-8)
    return lambda v: np.column_stack([np.ones(len(v)), (v - u) / s])


def utility(train, test, G):
    # Same ridge marginals and variance convention as directional.py.
    x, v, z, _ = train
    X = design(x)
    a = X(x)
    proj = np.linalg.solve(a.T @ a + np.diag([0] + [50] * x.shape[1]), a.T)
    w = proj @ v
    dev = v - a @ w
    cov = dev.T @ dev / len(x) + np.eye(v.shape[1]) * 1e-8
    b = proj @ z.reshape(len(x), -1)
    var = ((z - (a @ b).reshape(z.shape)) ** 2).mean(0).clip(min=1e-6)
    xt, vt, zt, _ = test
    mu = X(xt) @ w
    residual = zt - (X(xt) @ b).reshape(zt.shape)
    damp = np.exp(-0.5 * np.diag(G @ cov @ G.T))[:, None]
    d = signal(vt, G, 12) - damp * signal(mu, G, 12)
    return (residual * d / var).sum((1, 2)) / 4, (d * d / var).sum((1, 2)) / 4


def learn(a, b, G):
    # Predict a local nonnegative coefficient from out-of-block gain curves.
    u, v = [np.concatenate(t) for t in zip(utility(b, a, G), utility(a, b, G))]
    features = np.vstack([a[3], b[3]])
    X = design(features)
    h = X(features)
    reg = 50 * np.mean(v) * np.diag([0] + [1] * (h.shape[1] - 1))
    w = np.linalg.solve(
        h.T @ (h * v[:, None]) + reg + 1e-10 * np.eye(h.shape[1]), h.T @ u
    )
    return lambda f: X(f) @ w, w


def top(q, n=42):
    mask = np.zeros(len(q), bool)
    mask[np.argsort(-q, kind="stable")[:n]] = True
    return mask


def gain(terms, strength):
    u, v = terms
    return strength * u - 0.5 * strength**2 * v


def evaluate(train, test, G, ref):
    a, b = train
    score, w = learn(a, b, G)
    q = score(test[-1])
    selected = top(q)
    strength = np.clip(q, 0, 1.5)
    joined = stack(a, b)
    terms = utility(joined, test, G)
    reverse = utility(joined, test, G * [-1.0, 1.0])
    full = gain(terms, strength)
    flip = gain(reverse, strength)
    baseline = fit(joined[:3], G)[0](test[:3], ref)
    simple = top(test[-1][:, 0])
    fraction = top(test[-1][:, 1])
    # Select on all 275 observed packets, before using their targets.
    return dict(
        weights=w.tolist(),
        quartile=baseline["adaptive"],
        soft=full.mean(),
        selective=(full * selected).mean(),
        selected=full[selected].mean(),
        selected_flip=flip[selected].mean(),
        rest=full[~selected].mean(),
        by_power=full[simple].mean(),
        fraction_gain=(full * fraction).mean(),
        fraction_overlap=int((ref & fraction).sum()),
        ref_overlap=int((ref & selected).sum()),
        power_overlap=int((ref & simple).sum()),
        ref_gain=full[ref].mean(),
        active=int((strength > 0).sum()),
        selected_active=int((strength[selected] > 0).sum()),
        quintiles=[float(full[i].mean()) for i in np.array_split(q.argsort(), 5)],
        mask=np.flatnonzero(selected).tolist(),
        depth_groups=(full * selected).reshape(5, -1).mean(1).tolist(),
    )


def reference(folder, key):
    # Only the evaluation mask uses a supplied map.
    if (folder / (key + "power32.npz")).exists():
        data = np.load(folder / (key + "power32.npz"))
        co, v = data["co"], data["v"]
    else:
        co = np.load(folder / (key + "coords.npy"))
        v = np.load(folder / (key + "power_doppler.npy"))[1]
    z, x = np.meshgrid(
        np.linspace(0.006, 0.026, 25), np.linspace(-0.012, 0.012, 25), indexing="ij"
    )
    power = RegularGridInterpolator((co[:, 0, 2], co[0, :, 0]), v)((z, x))
    return top(power[:, 14:].ravel())


def main(folder):
    data = {}
    for k in ["Acq0", "Acq1"]:
        a = np.load(folder / (k + "beams.npz"))
        y, G = a["y"], a["matrix"]
        c = np.arange(len(y)) % 25
        data[k] = (
            [block(y, G, j, c < 11) for j in (0, 32)],
            block(y, G, 64, c >= 14),
            G,
            reference(folder, k),
        )
    rows = {}
    for k, (_, test, G, ref) in data.items():
        for source, (train, _, g, _) in data.items():
            np.testing.assert_allclose(G, g)
            tag = ("Local" if k == source else "Transfer") + k[-1]
            rows[tag] = evaluate(train, test, G, ref)
            print(
                tag,
                {k: round(float(v), 5) for k, v in rows[tag].items() if np.isscalar(v)},
            )
    later = {}
    for k in data:
        sample = np.load(folder / (k + "beams96.npz"))
        g = sample["matrix"]
        x = block(sample["y"], g, 0, np.arange(625) % 25 >= 14)
        for source, (train, _, G, _) in data.items():
            np.testing.assert_allclose(G, g)
            tag = ("Local" if k == source else "Transfer") + k[-1]
            # No map is used in the forward temporal check.
            r = evaluate(train, x, G, np.ones(275, bool))
            later[tag] = {
                k: v
                for k, v in r.items()
                if not k.endswith("overlap") and k != "ref_gain"
            }
            np.testing.assert_allclose(later[tag]["weights"], rows[tag]["weights"])
            print(
                "later",
                tag,
                {
                    k: round(float(v), 5)
                    for k, v in later[tag].items()
                    if np.isscalar(v)
                },
            )
    (OUT / "regional.json").write_text(
        json.dumps(dict(early=rows, later=later), allow_nan=False, indent=2) + "\n"
    )
    fig, ax = plt.subplots(1, 3, figsize=(11.7, 4.0), layout="constrained")
    tags = ["Local0", "Local1", "Transfer0", "Transfer1"]
    for panel, keys, labels, title in zip(
        ax,
        [
            ["quartile", "soft", "selective"],
            ["quartile", "soft", "selective"],
            ["ref_overlap", "fraction_overlap", "power_overlap"],
        ],
        [
            ["Quartile", "Learned", "Top 42 only"],
            ["Quartile", "Learned", "Top 42 only"],
            ["Learned", "Relative", "Absolute"],
        ],
        [
            "A   Frames 64–95, all sites",
            "B   Frames 96–127, all sites",
            "C   Overlap with 42 map sites",
        ],
    ):
        for j, (key, label) in enumerate(zip(keys, labels)):
            width = 0.78 / len(keys)
            panel.bar(
                np.arange(4) + width * (j - (len(keys) - 1) / 2),
                [(later if panel is ax[1] else rows)[t][key] for t in tags],
                0.94 * width,
                color=["#274969", "#008576", "#c07232"][j],
                label=label,
            )
        panel.axhline(0, lw=0.6, c="k")
        panel.axvline(1.5, ls=":", c=".7")
        panel.set_xticks(
            range(4), ["Local 0", "Local 1", "Other 0", "Other 1"], fontsize=9
        )
        panel.set_title(title, fontsize=11)
        panel.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.1),
            fontsize=8,
            ncol=len(keys),
            frameon=False,
            columnspacing=0.8,
            handlelength=1,
        )
        panel.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Nats per view spectrum")
    ax[2].set_ylim(0, 42)
    fig.savefig(OUT / "regional.png", dpi=155)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
