"""Finite velocity mixture for masked IQ with a translated speckle covariance."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import logsumexp, softmax
import matplotlib.pyplot as plt
import torch
from missing_iq import twente, TRAIN, TEST, iq

PUMPS = [80, 120, 160]
DT = 0.004
# Local transverse and axial components in mm/s, blood power fraction.
GRID = np.stack(
    np.meshgrid(
        np.arange(-210, 211, 30),
        np.arange(-60, 61, 10),
        [0.08, 0.45, 0.90],
        indexing="ij",
    ),
    -1,
).reshape(-1, 3)
COUNT = 4 * 3 * 3 * 2


def components(F, motion, grid=GRID):
    # Time-major ordering, three lateral pixels per row. Per-view local basis.
    axial = -F.mean(0) / np.linalg.norm(F.mean(0))
    rot = np.array([[axial[1], -axial[0]], axial])
    velocity = grid[:, :2] @ rot
    omega = velocity @ F.T
    t = np.repeat(np.arange(8), 3)
    x = np.tile(np.arange(3) * 0.75, 8)
    lag = t[:, None] - t
    dx = x[:, None] - x
    # Relative displacement projected along both local PSF axes.
    disp = grid[:, :2, None, None] * DT * lag * motion
    distance = (dx * rot[:, 0, None, None] - disp) / np.array([0.72, 0.35])[
        :, None, None
    ]
    overlap = np.exp(-0.25 * (distance**2).sum(1) - 0.10 * abs(lag))
    phase = omega[:, :, None, None] * lag - F[:, 0, None, None] * dx / DT
    blood = grid[:, 2, None, None, None] * overlap[:, None] * np.exp(1j * phase)
    tissue = (1 - grid[:, 2, None, None, None]) * np.exp(
        -0.005 * abs(lag) - 0.25 * (dx / 0.72) ** 2 - 1j * F[:, 0, None, None] * dx / DT
    )
    return velocity, blood, tissue


def logprob(k, u):
    # u is [view, time x pixel, packet, row]. Each row is one replicate.
    L = np.linalg.cholesky(k)
    a = np.linalg.inv(L)
    x = (a @ u.reshape(2, len(u[0]), -1)).reshape(len(k), 2, k.shape[-1], -1, 3)
    norm = np.log(np.pi) * k.shape[-1] + 2 * np.log(
        L.diagonal(axis1=-2, axis2=-1).real
    ).sum(-1)
    return -((abs(x) ** 2).sum((1, 2, 4)) + 3 * norm.sum(1)[:, None]).T


def encode(u, F, motion):
    x = u.reshape(-1, 3, 3, 2, 8)
    scale = np.sqrt((abs(x[..., :4]) ** 2).mean((1, 2, 4), keepdims=True)).clip(1e-14)
    x = (x / scale).transpose(3, 4, 2, 0, 1).reshape(2, 24, len(x), 3)
    v, b, t = components(F, motion)
    k = b + t + 0.05 * np.eye(24)
    obs = logprob(k[:, :, :12, :12], x[:, :12])
    future = logprob(k, x) - obs
    return obs - obs.max(1, keepdims=True), future, v


def table(root, motion):
    groups = []
    for p in PUMPS:
        for start in TRAIN + TEST:
            u, F, y, valid = twente(root, p, start, True)
            groups.append((p, start, u, F, y, valid))
    all_iq = np.concatenate([g[2] for g in groups])
    a, h, v = [], [], []
    for i, F in enumerate(groups[0][3][:49]):
        x, z, s = encode(all_iq[i::49], F, motion)
        a.append(x)
        h.append(z)
        v.append(s)

    def restore(parts):
        return np.stack(parts, 1).reshape(len(groups), 392, -1)

    obs, hidden = restore(a), restore(h)
    vel = np.tile(np.array(v), (8, 1, 1))
    return {
        (p, k): (obs[i], hidden[i], vel, y, ok)
        for i, (p, k, _, _, y, ok) in enumerate(groups)
    }


def train(a, h):
    # Calibrate evidence strength and mixture logits without optical labels.
    a, h = map(torch.from_numpy, (a, h))
    beta = torch.tensor(-2.0, dtype=torch.double, requires_grad=True)
    offsets = torch.zeros(a.shape[1], dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([beta, offsets], lr=0.065)
    rng = np.random.default_rng(700)
    for _ in range(400):
        ix = rng.integers(len(a), size=256)
        logw = (a[ix] * beta.sigmoid() + offsets).log_softmax(1)
        loss = -torch.logsumexp(logw + h[ix], 1).mean() + 0.04 * offsets.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(beta.sigmoid().detach()), offsets.detach().numpy()


def evaluate(sample, temp, offset):
    a, h, v, y, ok = sample
    w = softmax(a * temp + offset, axis=1)
    mean = (v * w[..., None]).sum(1)
    nll = (
        logsumexp(a * temp + offset, axis=1) - logsumexp(a * temp + offset + h, axis=1)
    ) / COUNT
    sq = ((mean - y) ** 2).sum(1)
    spread = ((v - mean[:, None]) ** 2).sum(2)
    coverage = (w * (spread < sq[:, None])).sum(1) < 0.9
    return dict(
        nll=[float(nll.mean())],
        sq=sq[ok].tolist(),
        cover=coverage[ok].tolist(),
        ids=np.where(ok)[0].tolist(),
    )


def metrics(rows):
    a = lambda k: np.concatenate([r[k] for r in rows])
    return [
        float(np.mean(a("nll"))),
        float(np.sqrt(a("sq").mean())),
        float(a("cover").mean()),
    ]


def anchor(trainset):
    # Secondary supervised control. Only in-fold optical pairs enter here.
    a, v, y = [np.concatenate([s[i][s[4]] for s in trainset]) for i in [0, 2, 3]]
    target = torch.from_numpy(
        softmax(-0.5 * (((v - y[:, None]) / 15) ** 2).sum(2), axis=1)
    )
    a = torch.from_numpy(a)
    coef = torch.tensor(-3.0, dtype=torch.double, requires_grad=True)
    offsets = torch.zeros(a.shape[1], dtype=torch.double, requires_grad=True)
    opt = torch.optim.Adam([coef, offsets], lr=0.08)
    rng = np.random.default_rng(705)
    for _ in range(400):
        ix = rng.integers(len(a), size=256)
        logw = (a[ix] * coef.sigmoid() + offsets).log_softmax(1)
        loss = -(logw * target[ix]).sum(1).mean() + 0.002 * offsets.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(coef.detach().sigmoid()), offsets.detach().numpy(), y.mean(0)


def run(root):
    records = []
    for tag, motion in [("Phase", False), ("Advection", True)]:
        bank = table(root, motion)
        for pump in PUMPS:
            trainset = [s for (p, k), s in bank.items() if p != pump and k in TRAIN]
            temp, b = train(*[np.concatenate([s[i] for s in trainset]) for i in [0, 1]])
            strength, prior, avg = anchor(trainset)
            truth = np.concatenate([bank[pump, k][3][bank[pump, k][4]] for k in TEST])
            constant = float(np.sqrt(((truth - avg) ** 2).sum(1).mean()))
            print("constant", pump, constant)
            for mode, t, w in [
                ("Optical", strength, prior),
                ("Prior", 0.0, prior),
                ("Fixed", 1.0, np.zeros_like(b)),
                ("Learned", temp, b),
            ]:
                rows = [evaluate(bank[pump, k], t, w) for k in TEST]
                m = metrics(rows)
                print(
                    tag,
                    mode,
                    pump,
                    t,
                    len(rows[0]["sq"]) + len(rows[1]["sq"]),
                    m,
                    flush=True,
                )
                records.append(
                    dict(
                        tag=tag,
                        mode=mode,
                        pump=pump,
                        temp=t,
                        offset=w.tolist(),
                        constant=constant,
                        test=rows,
                        scores=m,
                    )
                )
    (iq.OUT / "advective_iq.json").write_text(json.dumps(records, allow_nan=False))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, mode, color) in enumerate(
        [
            ("Phase", "Optical", "#9fb2ca"),
            ("Advection", "Optical", "#995e39"),
            ("Phase", "Learned", "#516788"),
            ("Advection", "Learned", "#007964"),
        ]
    ):
        r = [x for x in records if x["tag"] == tag and x["mode"] == mode]
        print(tag, mode, metrics([s for x in r for s in x["test"]]))
        for i, (a, label) in enumerate(
            zip(
                ax,
                [
                    "Masked IQ (nats / echo)",
                    "Optical vector RMSE (mm/s)",
                    "90% disk coverage (%)",
                ],
            )
        ):
            a.bar(
                np.arange(3) + 0.19 * (j - 1.5),
                [x["scores"][i] * (100 if i == 2 else 1) for x in r],
                0.185,
                label=tag + " / " + mode.lower(),
                color=color,
            )
            a.set(
                xticks=range(3),
                xticklabels=PUMPS,
                xlabel="Excluded pump setting",
                title=label,
            )
            a.spines[["top", "right"]].set_visible(False)
    ax[2].axhline(90, color="black", ls="--", lw=1)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False
    )
    fig.savefig(iq.OUT / "advective_iq.png", dpi=150)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(Path(sys.argv[1]))
