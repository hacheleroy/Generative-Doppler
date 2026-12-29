"""Hybrid conditional velocity distributions around a four-pulse profiled tone."""

from pathlib import Path
import sys, json
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from probe_velocity import (
    source,
    waterloo,
    combine,
    PUMPS,
    STARTS,
    iq,
    apply,
    invariant,
    encoding,
    project,
)
from cross_probe_optics import limits, calibrate, score, ensemble


def descriptors(u, F):
    # Profile a constant offset plus complex amplitude independently per site.
    ph = (torch.arange(256) - 127.5) * torch.pi / 128.0
    g = (1j * ph[:, None] * torch.arange(4)).exp()
    g = g - g.mean(1, keepdim=True)
    r = u - u.mean(-1, keepdim=True)
    z = (r @ (g / g.norm(dim=1, keepdim=True)).mH).abs().square().sum(1)
    peak, ix = z.max(-1)
    phi = ph[ix]
    quality = peak / r.abs().square().sum((1, 3)).clamp_min(1.0e-14)
    x = torch.cat([encoding(invariant(u), F), phi, quality], 1)
    return x, phi


def simulate(n):
    # Same phase dispersion and instrument ranges as the mixed phase control.
    phase = (2 * torch.rand(n, 2) - 1) * torch.pi
    size = (n, 9, 2, 6)
    rates = phase[:, None, :, None] + (
        0.02 + 0.68 * torch.rand(n, 1, 1, 1)
    ) * torch.randn(size)
    amp = torch.randn(size, dtype=torch.cfloat) / np.sqrt(6)
    u = torch.stack([(amp * (1j * j * rates).exp()).sum(-1) for j in range(4)], -1)
    u += torch.rand(n, 1, 1, 1) ** 2 * 0.6 * torch.randn_like(u)
    params = iq.instrument(n, "random")
    params[:, 2] = torch.exp(torch.empty(n).uniform_(np.log(0.2), np.log(5.0)))
    F = iq.matrix(params, torch.rand(n) * 0.8 - 0.4)
    return (*descriptors(u, F), phase)


def train(data, seed, residual):
    torch.manual_seed(seed)
    u, v, F = data
    real = (*descriptors(u, F), apply(F, v))
    x, phi, y = combine([real, simulate(len(u))])
    net = iq.Posterior(x)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    target = 50 * (y - phi if residual else y)
    for step in range(1100):
        k = torch.randint(len(x), (256,))
        loss = -iq.logprob(*net(x[k]), target[k]).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
    return net.eval()


def combine_laws(learned, tone, weight):
    # Scalar weight per packet. Endpoints are represented by zero mixture mass.
    w, m, s = learned
    a, b, c = tone
    return (
        torch.cat([w + weight.log(), a + torch.log1p(-weight)], 1),
        torch.cat([m, b], 1),
        torch.cat([s, c], 1),
    )


def law(nets, tag, batch, constant, reference=None):
    u, _, F = batch
    x, phi = descriptors(u, F)
    if tag in ("Tone", "Scaled", "Gated"):
        tone = (
            torch.zeros(len(u), 1, dtype=torch.double),
            phi[:, None].double(),
            constant.expand(len(u), 1, 2).double(),
        )
    if tag == "Tone":
        return tone
    if tag in ("Scaled", "Gated"):
        # Exploratory transfer rule. Match phase noise to the measured phase
        # sensitivity ratio, keeping an approximately constant velocity scale.
        ratio = F.double().norm(dim=2) / reference
        # Ignore roundoff in the norm of equal-sensitivity steering rows.
        ratio = torch.where(abs(ratio - 1.0) < 1.0e-6, torch.ones_like(ratio), ratio)
        tone = (tone[0], tone[1], tone[2] * ratio[:, None])
        if tag == "Scaled":
            return tone
    w, m, s = ensemble(nets, x)
    loc = m / 50
    if tag in ("Residual", "Gated"):
        loc = loc + phi[:, None]
    learned = (w, loc, s / 50)
    if tag == "Gated":
        return combine_laws(learned, tone, ratio.mean(1, keepdim=True).clamp(max=1.0))
    return learned


def draw(dist, F, count):
    # Keep the within-component velocity covariance by sampling in phase space.
    w, m, s = dist
    ids = torch.multinomial(w.exp(), count, replacement=True)
    ix = (torch.arange(len(ids))[:, None], ids)
    z = m[ix] + s[ix] * torch.randn_like(m[ix])
    return z @ torch.linalg.inv(F.double()).mT


def evaluate(nets, tag, batch, constant, factor, reference):
    _, v, F = batch
    dist = law(nets, tag, batch, constant, reference)
    result = score(limits(project(dist, F)), v, factor)
    logp = (
        iq.logprob(*dist, apply(F.double(), v.double()))
        + torch.linalg.slogdet(F.double()).logabsdet
    )
    result["nll"] = float(-logp.mean())
    return result


def run(root):
    torch.set_num_threads(1)
    fit = combine([source(root, 448, p) for p in PUMPS])
    u, v, F = fit
    sd = (apply(F, v) - descriptors(u, F)[1]).square().mean(0).sqrt()
    calib = [source(root, 384, p) for p in PUMPS]
    test = [("Twente", p, t, source(root, t, p)) for t in STARTS for p in PUMPS]
    test.extend((k, None, t, b) for k in ["Acq0", "Acq1"] for t, b in waterloo(root, k))
    rows = [dict(key=k, pump=p, start=t) for k, p, t, b in test]
    factors = {}
    reference = F.double().norm(dim=2).median(0).values
    nets = []
    for tag in ("Tone", "Scaled", "Direct", "Residual", "Gated"):
        if tag in ("Direct", "Residual"):
            nets = [train(fit, seed, tag == "Residual") for seed in [5901, 5902, 5903]]
        held = [
            (limits(project(law(nets, tag, b, sd, reference), b[2])), b[1])
            for b in calib
        ]
        factor = calibrate(held)
        factors[tag] = factor
        for row, (_, _, _, b) in zip(rows, test):
            row[tag] = evaluate(nets, tag, b, sd, factor, reference)
        print(tag, factor, flush=True)
    out = dict(
        reference=reference.tolist(), phase_sd=sd.tolist(), factors=factors, rows=rows
    )
    (iq.OUT / "tone_residual.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained")
    for j, key in enumerate(["Twente", "Acq0", "Acq1"]):
        rows = [r for r in out["rows"] if r["key"] == key]
        for i, (tag, c) in enumerate(
            zip(out["factors"], ["#7b8ea8", "#4669a0", "#b96c36", "#007969", "#79549b"])
        ):
            vals = [
                [r[tag]["rmse"], r[tag]["nll"], r[tag]["scaled"]["coverage"]]
                for r in rows
            ]
            for a, x in zip(ax, np.mean(vals, axis=0)):
                a.bar(
                    j + 0.17 * (i - 2), x, 0.16, color=c, label=tag if j == 0 else None
                )
    ax[2].axhline(0.8, color=".25", ls="--", lw=1)
    for a, title in zip(
        ax, ["Vector RMSE (mm/s)", "Joint NLL (nats)", "Rescaled 80% coverage"]
    ):
        a.set(xticks=range(3), xticklabels=["Twente", "Acq0", "Acq1"], title=title)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(iq.OUT / "tone_residual.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
