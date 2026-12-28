"""Four transmissions through a moving 2-D vessel. SI units throughout."""

import json, sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import fftconvolve
from wall_velocity import OUT, SEEDS, learn, read, patches, fit_gate, estimate, velocity

C, FC, FS, PRF = 1540.0, 5e6, 80e6, 4000.0
NY = C * PRF / (4 * FC)
EL = (np.arange(48) - 23.5) * 0.00028
TIMES = (np.arange(4) - 1.5) / PRF
A, B = np.sqrt(0.75), 0.5
Z0 = 0.023
N = 3200
T0 = 10e-6
u = np.arange(-32, 33) / FS
pulse = np.exp(-0.5 * (u * FC / 0.4) ** 2 - 2j * np.pi * FC * u)


def speed(r, radius, reverse):
    return (
        0.4
        * np.maximum(0, 1 - (r / radius) ** 2)
        * (np.tanh(6 * r / radius) if reverse else 1)
    )


def position(s, r, v, wall, t):
    l = s + v * t
    d = r + wall * t
    return A * l - B * d, Z0 + B * l + A * d


def bins(x, z):
    arrival = (z + np.hypot(x - EL[:, None], z)) / C
    f = (arrival - T0) * FS
    i = f.astype(int)
    assert i.min() > 32 and i.max() < N - 33
    return i + N * np.arange(len(EL))[:, None], f - i


def focus(x, z):
    i, d = bins(x, z)
    w = 1 + np.cos(np.pi * np.clip((x - EL[:, None]) / 0.006, -1, 1))
    w /= w.sum(0)

    def das(trace):
        v = trace.ravel()
        return (w * ((1 - d) * v[i] + d * v[i + 1])).sum(0)

    return das


def packet(scene, v, wall, das):
    s, r, amp = scene
    output = []
    for t in TIMES:
        x, z = position(s, r, v, wall, t)
        i, d = bins(x, z)

        def deposit(j, w):
            return np.bincount(j.ravel(), (amp * w).ravel(), minlength=N * len(EL))

        imp = (deposit(i, 1 - d) + deposit(i + 1, d)).reshape(len(EL), N)
        output.append(das(fftconvolve(imp, pulse[None], mode="same", axes=-1)))
    return np.stack(output, -1)


def cloud(g, rad, tissue):
    width = 0.0015 if tissue else rad
    n = int(round(70e6 * 0.012 * 2 * width))
    s = g.uniform(-0.006, 0.006, n)
    r = g.uniform(-width, width, n)
    amp = g.standard_normal(n)
    if tissue:
        amp *= np.where(abs(r) < 0.00012, 32.0, 12.0)
        r += np.where(r > 0, rad, -rad)
    return s, r, amp


def study(nets, gate):
    z, x = np.mgrid[-25:26, -25:26] * 0.00012
    s = A * x + B * z
    r = A * z - B * x
    das = focus(x.ravel(), Z0 + z.ravel())
    rows = []
    for seed in range(8):
        print(seed, flush=True)
        for radius in [0.001, 0.002]:
            g = np.random.default_rng(6250 + seed + int(radius * 10000))
            blood = cloud(g, radius, False)
            tissue = cloud(g, radius, True)
            # Same sites (inside at all four echoes) and scatterers across motion conditions.
            mask = (abs(s) <= 0.0015) & (abs(r) < radius - 0.03 * max(abs(TIMES)))
            edge = radius - abs(r[mask]) < 0.00035
            noise = (
                g.standard_normal(x.shape + (4,))
                + 1j * g.standard_normal(x.shape + (4,))
            ) / np.sqrt(2)
            for wall in [0.0, -0.03, 0.03]:
                clutter = packet(tissue, 0, wall, das).reshape(noise.shape)
                for rev in [False, True]:
                    flow = packet(
                        blood, speed(blood[1], radius, rev), wall, das
                    ).reshape(noise.shape)
                    truth = B * speed(r[mask], radius, rev) + A * wall
                    mix = (
                        flow
                        + clutter
                        + noise * np.sqrt(np.mean(abs(flow[mask]) ** 2) * 0.001)
                    )
                    p = patches(mix, mask)
                    vs, iq = estimate(p, nets, gate, NY)
                    iq["Mean"] = p[:, 4] - p[:, 4].mean(-1, keepdims=True)
                    vs["Clean"] = velocity(flow[mask], NY)
                    # Oracle assumes the true axial component of wall motion is known.
                    ph = np.exp(-1j * np.pi * (TIMES * PRF) * (wall * A / NY))
                    oracle, demod = estimate(p * ph, nets, gate, NY)
                    iq["Oracle"] = demod["Patch"] * ph.conj()
                    vs["Oracle"] = oracle["Patch"] + wall * A
                    for region, idx in [("Edge", edge), ("Core", ~edge)]:
                        target = flow[mask][idx]
                        rows.append(
                            dict(
                                seed=seed,
                                diameter_mm=radius * 2000,
                                wall=wall,
                                reverse=rev,
                                region=region,
                                n=int(idx.sum()),
                                rmse={
                                    k: float(
                                        np.sqrt(np.mean((v[idx] - truth[idx]) ** 2))
                                    )
                                    for k, v in vs.items()
                                },
                                nmse={
                                    k: float(
                                        np.mean(abs(u[idx] - target) ** 2)
                                        / np.mean(abs(target) ** 2)
                                    )
                                    for k, u in iq.items()
                                },
                                clutter_db=float(
                                    10
                                    * np.log10(
                                        np.mean(abs(clutter[mask][idx]) ** 2)
                                        / np.mean(abs(target) ** 2)
                                    )
                                ),
                            )
                        )
    return rows


def save(rows):
    summary = {}
    for region in ["Edge", "Core"]:
        for moving in [False, True]:
            q = [r for r in rows if r["region"] == region and bool(r["wall"]) == moving]
            tag = region + (" moving" if moving else " fixed")
            summary[tag] = {
                m: {k: np.mean([r[m][k] for r in q]) for k in q[0][m]}
                for m in ["rmse", "nmse"]
            }
    (OUT / "advected.json").write_text(
        json.dumps(dict(summary=summary, rows=rows), indent=1, allow_nan=False)
    )
    fig, ax = plt.subplots(1, 4, figsize=(13.2, 3.8), layout="constrained")
    r = np.linspace(-1, 1, 101)
    for rev, color in zip([False, True], ["#355977", "#008375"]):
        v = B * speed(r, 1, rev)
        ax[0].plot(r, v, color=color, label="Reversing" if rev else "Parabolic")
        ax[0].plot(r, v + A * 0.03, color=color, ls="--")
    ax[0].set(xlabel="Normalized radius", ylabel="Axial velocity (m/s)")
    ax[0].legend(frameon=False, fontsize=8)
    for j, key in enumerate(["Edge", "Core"], 1):
        for i, k in enumerate(
            ["Clean", "Pool", "Pixel", "Patch", "Adaptive", "Oracle"]
        ):
            ax[j].bar(
                np.arange(2) + 0.15 * (i - 2.5),
                [summary[key + " " + mode]["rmse"][k] for mode in ["fixed", "moving"]],
                0.14,
                label=k,
                color=[
                    "#84939b",
                    "#355977",
                    "#ce8540",
                    "#008375",
                    "#82578b",
                    "#992e3e",
                ][i],
            )
        ax[j].set(
            xticks=[0, 1], xticklabels=["Fixed", "Moving"], ylabel="Mean RMSE (m/s)"
        )
    for a in ax[1:3]:
        a.set_ylim(0, 0.1)
    for i, k in enumerate(["Pixel", "Patch", "Adaptive", "Oracle"]):
        ax[3].plot(
            [0, 1],
            [summary["Edge " + mode]["nmse"][k] for mode in ["fixed", "moving"]],
            marker=["o", "s", "x", "+"][i],
            color=["#ce8540", "#008375", "#82578b", "#992e3e"][i],
            ls=["-", "-", "--", "-"][i],
        )
    ax[3].set(
        yscale="log",
        xticks=[0, 1],
        xticklabels=["Fixed", "Moving"],
        ylabel="Blood IQ NMSE",
    )
    ax[3].axhline(1, color="gray", ls=":")
    for a, title in zip(
        ax,
        [
            "A   Flow profiles",
            "B   Within 0.35 mm",
            "C   Interior",
            "D   Within 0.35 mm",
        ],
    ):
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=6,
        frameon=False
    )
    fig.savefig(OUT / "advected.png", dpi=165)


if __name__ == "__main__":
    train, _ = read(Path(sys.argv[1]))
    nets = [learn(train, i) for i in SEEDS]
    save(study(nets, fit_gate(train, nets)))
