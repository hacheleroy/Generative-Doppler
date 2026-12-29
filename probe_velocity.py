"""Learn a dimensionless two-view Doppler posterior and transfer via acquisition geometry."""

import sys, json
import numpy as np
from pathlib import Path
import torch

import matplotlib.pyplot as plt
from conditional_iq import load, PUMPS
import iq_sbi as iq
from cross_probe_optics import ensemble, limits, score, calibrate, STARTS


def source(root, start, p):
    u, v, t = load(root, p, start)
    return u, v, iq.matrix(iq.instrument(len(t), "fixed"), t)


def waterloo(root, key):
    from water_vectors import maps

    d = np.load(root / (key + "beams.npz"))
    v, power = maps(root, key)
    z, x = np.mgrid[1:24, 1:24]
    dz, dx = np.mgrid[-1:2, -1:2]
    grid = (z * 25 + x).ravel()
    ids = grid[:, None] + (dz * 25 + dx).ravel()
    for i, start in enumerate((32, 64, 80)):
        u = d["y"][ids][:, :, [0, 3], start : start + 4]
        mask = power[i, grid] >= np.quantile(power[i, grid], 0.85)
        F = torch.Tensor(d["matrix"][[0, 3]] / 1000).expand(int(mask.sum()), 2, 2)
        yield start, (
            torch.tensor(u[mask], dtype=torch.cfloat),
            torch.Tensor(v[i, grid[mask]] * 1000),
            F,
        )


def lag(u):
    r = u - u.mean(-1, keepdim=True)
    return (r[..., 1:] * r[..., :-1].conj()).sum((1, 3)).angle()


def apply(A, x):
    return (A @ x.unsqueeze(-1)).squeeze(-1)


def invariant(u):
    # Dimensionless, invariant to constant clutter and a separate complex gain per view.
    if u.shape[1:] != (9, 2, 4):
        raise ValueError("two views of a four-echo patch required")
    r = u - u.mean(-1, keepdim=True)
    r = r.transpose(1, 2)
    C = r.mH @ r
    C = C / C.diagonal(dim1=-1, dim2=-2).real.sum(-1)[..., None, None].clamp_min(1e-18)
    return torch.view_as_real(C).flatten(1)


def simulated(n):
    # Train in phase per pulse. Each view is a short mixture of moving scatterers.
    phase = (2 * torch.rand(n, 2) - 1) * torch.pi
    size = (n, 9, 2, 6)
    sigma = 0.02 + 0.68 * torch.rand(n, 1, 1, 1)
    rates = phase[:, None, :, None] + sigma * torch.randn(size)
    amp = torch.randn(size, dtype=torch.cfloat) / np.sqrt(size[-1])
    u = torch.stack([(amp * (1j * j * rates).exp()).sum(-1) for j in range(4)], -1)
    u += torch.rand(n, 1, 1, 1) ** 2 * 0.6 * torch.randn_like(u)
    return invariant(u), phase


def encoding(x, F):
    # Log phase sensitivity per view plus normalized projection rows.
    scale = F.norm(dim=2, keepdim=True)
    return torch.cat([x, (F / scale).flatten(1), scale.squeeze(-1).log()], 1)


def profile(u):
    # Profile out unknown complex amplitude and constant background per site.
    ph = (torch.arange(256) - 127.5) * torch.pi / 128.0
    g = (1j * ph[:, None] * torch.arange(4)).exp()
    g = g - g.mean(1, keepdim=True)
    z = (u - u.mean(-1, keepdim=True)) @ (g / g.norm(dim=1, keepdim=True)).mH
    return ph[z.abs().square().sum(1).argmax(-1)]


def train(seed, mode, train_data):
    torch.manual_seed(seed)
    u, v, F = train_data
    x = invariant(u)
    y = apply(F, v) if mode != "Velocity" else v / 50.0
    if mode == "Simulation":
        x, y = map(torch.cat, zip(*[simulated(1024) for _ in range(16)]))
    if mode == "Mixed":
        # Equal measured/simulated mass. Draw instruments independently of phase.
        n = len(x)
        sx, sy = simulated(n)
        params = iq.instrument(n, "random")
        params[:, 2] = torch.exp(torch.empty(n).uniform_(np.log(0.2), np.log(5.0)))
        mat = iq.matrix(params, torch.rand(n) * 0.8 - 0.4)
        x = torch.cat([encoding(x, F), encoding(sx, mat)])
        y = torch.cat([y, sy])
    # Same density family and number of gradient updates for all methods.
    net = iq.Posterior(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for step in range(1100):
        k = torch.randint(len(x), (256,))
        loss = -iq.logprob(*net(x[k]), y[k] * 50).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    return net.eval()


def project(law, F):
    # Transform each diagonal phase Gaussian to Cartesian velocity.
    # Return its marginal SDs for equal-tail coordinate intervals.
    w, m, s = law
    A = torch.linalg.inv(F.double())
    return w, m @ A.mT, ((s * s) @ A.square().mT).sqrt()


def bounds(nets, mode, u, F):
    x = invariant(u)
    w, m, s = ensemble(nets, encoding(x, F) if mode == "Mixed" else x)
    if mode == "Velocity":
        return limits((w, m, s))
    return limits(project((w, m / 50, s / 50), F))


def combine(rows):
    return tuple(torch.cat(xs) for xs in zip(*rows))


def run(root):
    torch.set_num_threads(1)
    fit = combine([source(root, 448, p) for p in PUMPS])
    calib = [source(root, 384, p) for p in PUMPS]
    test = [("Twente", p, t, source(root, t, p)) for t in STARTS for p in PUMPS]
    test.extend((k, None, t, b) for k in ["Acq0", "Acq1"] for t, b in waterloo(root, k))
    rows = []
    for key, p, start, (u, v, F) in test:
        a = apply(torch.linalg.inv(F), lag(u))
        rows.append(
            dict(
                key=key,
                pump=p,
                start=start,
                profile=float(
                    (apply(torch.linalg.inv(F), profile(u)) - v)
                    .square()
                    .sum(1)
                    .mean()
                    .sqrt()
                ),
                lag=float((a - v).square().sum(1).mean().sqrt()),
                outside=float((abs(apply(F, v)) > torch.pi).any(1).float().mean()),
            )
        )
    factors = {}
    for mode in ("Velocity", "Phase", "Simulation", "Mixed"):
        nets = [train(seed, mode, fit) for seed in [5801, 5802, 5803]]
        factor = calibrate([(bounds(nets, mode, u, F), v) for u, v, F in calib])
        factors[mode] = factor
        for row, (_, _, _, (u, v, F)) in zip(rows, test):
            row[mode] = score(bounds(nets, mode, u, F), v, factor)
        print(mode, factor, flush=True)
    out = dict(rows=rows, factors=factors)
    (iq.OUT / "probe_velocity.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for a, key in zip(ax, ("Twente", "Acq0", "Acq1")):
        rows = [r for r in out["rows"] if r["key"] == key]
        for j, k in enumerate(
            ["lag", "profile", "Velocity", "Phase", "Simulation", "Mixed"]
        ):
            e = [r[k] if j < 2 else r[k]["rmse"] for r in rows]
            a.bar(
                j,
                np.mean(e),
                color=[
                    "#8494a9",
                    "#abb8ca",
                    "#48689e",
                    "#b17036",
                    "#007769",
                    "#75559a",
                ][j],
            )
            a.scatter(j + np.linspace(-0.15, 0.15, len(e)), e, c="#252f3f", s=13)
        a.set(
            xticks=range(6),
            xticklabels=["Lag", "Tone", "Vel.", "Phase", "Sim.", "Mix"],
            title=key if key == "Twente" else "Waterloo " + key,
        )
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Vector RMSE (mm/s)")
    fig.savefig(iq.OUT / "probe_velocity.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
