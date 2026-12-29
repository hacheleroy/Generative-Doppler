"""Learn confidence from Acq0. Reserve Acq1 for interval scaling only."""

from pathlib import Path
import sys, json
import numpy as np
import torch
import matplotlib.pyplot as plt
from tone_residual import (
    descriptors,
    law,
    combine_laws,
    train,
    source,
    combine,
    apply,
    iq,
    waterloo,
    PUMPS,
    calibrate,
    project,
    limits,
    score,
)

HOLDOUT = ("Acq2", "Acq3", "Acq10", "Acq20")
TAGS = ("Tone", "Residual", "Sensitivity", "Constant", "Local")


def features(u, F):
    # No power maps, velocity labels or recording IDs at inference.
    x, phi = descriptors(u, F)
    r = u - u.mean(-1, keepdim=True)
    z = (r[..., 1:] * r[..., :-1].conj()).sum(-1)
    concentration = z.sum(1).abs() / z.abs().sum(1).clamp_min(1.0e-14)
    return torch.cat(
        [x[:, -2:], phi.abs(), concentration, (phi[:, 0] - phi[:, 1]).abs()[:, None]], 1
    ).double()


def fit_gate(x, a, b):
    # a and b are log densities of the observed targets under frozen experts.
    mu = x.mean(0)
    scale = x.std(0).clamp_min(1e-6) if x.shape[1] else mu.clone()
    X = ((x - mu) / scale).clamp(-4, 4)
    theta = torch.zeros(x.shape[1] + 1, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        h = X @ theta[1:] + theta[0]
        loss = -torch.logaddexp(
            a + torch.nn.functional.logsigmoid(h),
            b + torch.nn.functional.logsigmoid(-h),
        ).mean()
        loss = loss + 0.01 * theta[1:].square().sum() + 1.0e-5 * theta[0].square()
        loss.backward()
        return loss

    opt.step(closure)
    return mu, scale, theta.detach()


def gate(model, x):
    mu, scale, theta = model
    return (
        ((x[:, : len(mu)] - mu) / scale).clamp(-4, 4) @ theta[1:] + theta[0]
    ).sigmoid()[:, None]


def density(dist, F, v):
    return (
        iq.logprob(*dist, apply(F.double(), v.double()))
        + torch.linalg.slogdet(F.double()).logabsdet
    )


def run(root):
    torch.set_num_threads(1)
    fit = combine([source(root, 448, p) for p in PUMPS])
    u, v, F = fit
    sd = (apply(F, v) - descriptors(u, F)[1]).square().mean(0).sqrt()
    reference = F.double().norm(dim=2).median(0).values
    nets = [train(fit, seed, True) for seed in [5901, 5902, 5903]]

    @torch.no_grad()
    def experts(b):
        return [law(nets, tag, b, sd, reference) for tag in ("Residual", "Scaled")]

    u, v, F = combine([b for _, b in waterloo(root, "Acq0")])
    x = features(u, F)
    logp = [density(d, F, v) for d in experts((u, v, F))]
    models = {
        key: fit_gate(xx, *logp) for key, xx in [("Constant", x[:, :0]), ("Local", x)]
    }
    print(models, flush=True)

    def predict(b):
        u, _, F = b
        x = features(u, F)
        a, t = experts(b)
        w = {k: gate(m, x) for k, m in models.items()}
        w["Sensitivity"] = (
            (F.double().norm(dim=2) / reference).mean(1, keepdim=True).clamp(max=1.0)
        )
        return (
            dict(
                Tone=t, Residual=a, **{k: combine_laws(a, t, z) for k, z in w.items()}
            ),
            w,
        )

    held = {tag: [] for tag in TAGS}
    for _, b in waterloo(root, "Acq1"):
        for k, d in predict(b)[0].items():
            held[k].append((limits(project(d, b[2])), b[1]))
    factors = {k: calibrate(z) for k, z in held.items()}
    rows = []
    for key in HOLDOUT:
        for start, b in waterloo(root, key):
            _, v, F = b
            laws, w = predict(b)
            row = dict(
                key=key,
                start=start,
                weights={k: p.flatten().tolist() for k, p in w.items()},
            )
            for k, d in laws.items():
                bounds = limits(project(d, F))
                row[k] = score(bounds, v, factors[k])
                row[k]["nll"] = float(-density(d, F, v).mean())
            # Retrospective phase diagnostic. Never condition predictions on it.
            y = apply(F, v)
            e = descriptors(b[0], F)[1] - y
            large = (abs(e) > torch.pi).any(1)
            loss = apply(torch.linalg.inv(F), e).square().sum(1)
            row["phase_check"] = dict(
                outside=int((abs(y) > torch.pi).any(1).sum()),
                large=int(large.sum()),
                large_sse=float(loss[large].sum()),
                sse=float(loss.sum()),
            )
            rows.append(row)
    result = dict(
        rows=rows,
        models={k: [a.tolist() for a in m] for k, m in models.items()},
        factors=factors,
    )
    (iq.OUT / "local_confidence.json").write_text(json.dumps(result, allow_nan=False))
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    for j, key in enumerate(HOLDOUT):
        part = [r for r in rows if r["key"] == key]
        for i, (tag, c) in enumerate(
            zip(TAGS, ["#7b8ea8", "#b96c36", "#4669a0", "#79549b", "#007969"])
        ):
            vals = np.mean(
                [
                    [r[tag]["rmse"], r[tag]["nll"], r[tag]["scaled"]["coverage"]]
                    for r in part
                ],
                axis=0,
            )
            for a, x in zip(ax, vals):
                a.bar(
                    j + 0.165 * (i - 2), x, 0.16, color=c, label=tag if j == 0 else None
                )
            print(key, tag, vals)
    ax[2].axhline(0.8, color=".25", ls="--", lw=1)
    ax[1].set_ylim(bottom=0)
    for a, title in zip(
        ax, ["Vector RMSE (mm/s)", "Joint NLL (nats)", "Rescaled 80% coverage"]
    ):
        a.set(xticks=range(4), xticklabels=HOLDOUT, title=title)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False
    )
    fig.savefig(iq.OUT / "local_confidence.png", dpi=165)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
