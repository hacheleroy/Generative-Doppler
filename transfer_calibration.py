"""Multi-window and cross-probe replay of a frozen conditional four-pulse posterior."""

import json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import iq_sbi as iq
from conditional_iq import Scales, invert, load, PUMPS, test_features as encode

STARTS = (0, 64, 128, 256)


def refit(root):
    # Recreate the inverse estimators from archived forward weights and source pairs.
    _, v, t = tuple(torch.cat(xs) for xs in zip(*[load(root, p, 448) for p in PUMPS]))
    saved = json.loads((iq.OUT / "conditional_iq.json").read_text())
    models = {}
    for mode in ("Global", "Conditional"):
        net = Scales(mode)
        net.load_state_dict(
            {k: torch.tensor(w) for k, w in saved["scales"][mode].items()}
        )
        models[mode] = [invert(net, v, t, s) for s in iq.SEEDS]
    return models, v.mean(0), t.median()


@torch.no_grad()
def ensemble(nets, x):
    w, m, s = [torch.cat(items, dim=1) for items in zip(*[net(x) for net in nets])]
    return (w - np.log(len(nets))).double(), m.double(), s.double()


def transport(law, A):
    # Exact coordinate marginals after the linear phase map for diagonal components.
    w, m, s = law
    return w, m @ A.T, (s.square() @ A.square().T).sqrt()


def limits(law):
    w, m, s = law
    center = (w.exp()[..., None] * m).sum(1)

    def quantile(p):
        lo = (m - 10 * s).amin(1)
        hi = (m + 10 * s).amax(1)
        for _ in range(32):
            mid = (lo + hi) / 2
            c = (w.exp()[..., None] * torch.special.ndtr((mid[:, None] - m) / s)).sum(1)
            lo, hi = torch.where(c < p, mid, lo), torch.where(c < p, hi, mid)
        return (lo + hi) / 2

    return center, quantile(0.10), quantile(0.90)


def calibrate(rows):
    # Expand equal-tail intervals about their midpoint. Give each pump equal weight.
    values = []
    weights = []
    for (_, lo, hi), y in rows:
        err = abs(2 * y - lo - hi) / (hi - lo).clamp_min(1.0e-9)
        values.append(err.flatten())
        weights.append(torch.ones_like(err.flatten()) / err.numel())
    scores, idx = torch.cat(values).sort()
    w = torch.cat(weights)[idx].cumsum(0)
    return float(scores[torch.searchsorted(w, 0.8 * w[-1])])


def score(bounds, y, factor):
    m, lo, hi = bounds
    residual = abs(y - (lo + hi) / 2)
    width = hi - lo

    def interval(k):
        miss = torch.relu(residual - width * k / 2)
        return dict(
            coverage=float((miss == 0).double().mean()),
            width=float((width * k).mean()),
            interval_score=float((width * k + 10 * miss).mean()),
        )

    return dict(
        n=len(y),
        rmse=float((m - y).square().sum(1).mean().sqrt()),
        raw=interval(1),
        scaled=interval(factor),
    )


def twente(root, models, prior):
    held = [load(root, p, 384) for p in PUMPS]
    factors = {
        tag: calibrate([(limits(ensemble(nets, encode(u, t))), y) for u, y, t in held])
        for tag, nets in models.items()
    }
    rows = []
    for start in STARTS:
        for p in PUMPS:
            u, y, t = load(root, p, start)
            row = dict(
                start=start,
                pump=p,
                prior=float((y - prior).square().sum(1).mean().sqrt()),
            )
            for tag, nets in models.items():
                row[tag] = score(limits(ensemble(nets, encode(u, t))), y, factors[tag])
            rows.append(row)
    return dict(
        factors=factors, twente=rows, calibration_n=sum(len(y) for u, y, t in held)
    )


def water(root, models, angle, factor):
    from water_vectors import maps

    result = []
    z, x = np.mgrid[1:24, 1:24]
    dz, dx = np.mgrid[-1:2, -1:2]
    grid = (z * 25 + x).ravel()
    ids = grid[:, None] + (dz * 25 + dx).ravel()
    F = iq.matrix(iq.instrument(1, "fixed"), angle[None])[0].double()
    for key in ["Acq0", "Acq1"]:
        d = np.load(root / (key + "beams.npz"))
        v, power = maps(root, key)
        G = torch.tensor(d["matrix"][[0, 3]], dtype=torch.double) / 1000
        A = torch.linalg.solve(G, F)
        for i, start in enumerate([32, 64, 80]):
            # Only the two outer views of each four-frame packet reach the model.
            u = torch.tensor(
                d["y"][ids][:, :, [0, 3], start : start + 4], dtype=torch.cfloat
            )
            mask = power[i, grid] >= np.quantile(power[i, grid], 0.85)
            y = torch.tensor(v[i, grid[mask]] * 1000, dtype=torch.double)
            law = ensemble(
                models["Conditional"], encode(u[mask], angle.expand(int(mask.sum())))
            )
            row = dict(
                key=key,
                start=start,
                zero=float(y.square().sum(1).mean().sqrt()),
                direct=score(limits(law), y, factor),
                phase=score(limits(transport(law, A)), y, factor),
            )
            r = u[mask] - u[mask].mean(-1, keepdim=True)
            lag = (r[..., 1:] * r[..., :-1].conj()).sum(
                (1, 3)
            ).angle().double() @ torch.linalg.inv(G).T
            row["lag"] = float((lag - y).square().sum(1).mean().sqrt())
            result.append(row)
    return result


def run(root):
    torch.set_num_threads(1)
    models, prior, angle = refit(root)
    out = twente(root, models, prior)
    print(out["factors"], flush=True)
    out["water"] = water(root, models, angle, out["factors"]["Conditional"])
    (iq.OUT / "transfer_calibration.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for j, k in enumerate(["prior", "Global", "Conditional"]):
        vals = [
            np.mean(
                [
                    r[k] if j == 0 else r[k]["rmse"]
                    for r in out["twente"]
                    if r["start"] == s
                ]
            )
            for s in STARTS
        ]
        ax[0].bar(
            np.arange(4) + 0.26 * (j - 1),
            vals,
            0.25,
            color=["#a2acbc", "#48689e", "#007868"][j],
            label=k.capitalize(),
        )
    ax[0].set(
        xticks=range(4),
        xticklabels=STARTS,
        title="Twente RMSE (mm/s)",
        xlabel="Window start",
    )
    for j, label in enumerate(["raw", "scaled"]):
        a = [
            np.mean(
                [
                    r["Conditional"][label]["coverage"]
                    for r in out["twente"]
                    if r["pump"] == p
                ]
            )
            for p in PUMPS
        ]
        ax[1].bar(
            np.arange(3) + 0.36 * (j - 0.5),
            a,
            0.35,
            color=["#48689e", "#007868"][j],
            label=label.capitalize(),
        )
    ax[1].axhline(0.8, color=".3", ls="--", lw=1)
    ax[1].set(
        xticks=range(3),
        xticklabels=PUMPS,
        title="Twente 80% intervals",
        xlabel="Pump (V)",
        ylim=(0, 1.25),
    )
    for j, k in enumerate(["zero", "lag", "direct", "phase"]):
        vals = [
            np.mean(
                [
                    r[k] if j < 2 else r[k]["rmse"]
                    for r in out["water"]
                    if r["key"] == f"Acq{i}"
                ]
            )
            for i in [0, 1]
        ]
        ax[2].bar(
            np.arange(2) + 0.2 * (j - 1.5),
            vals,
            0.19,
            color=["#a2acbc", "#b2713a", "#48689e", "#007868"][j],
            label=k.capitalize(),
        )
    ax[2].set(
        xticks=[0, 1],
        xticklabels=["Acq0", "Acq1"],
        title="Waterloo RMSE (mm/s)",
        xlabel="Carotid recording",
    )
    for i, a in enumerate(ax):
        if i != 1:
            a.set_ylim(0, 1.4 * a.get_ylim()[1])
        a.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(iq.OUT / "transfer_calibration.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
