"""Cross-fitted 16-echo to four-echo velocity distribution distillation."""

import json, sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import matplotlib.pyplot as plt
from packet_process import (
    prepare,
    acquire,
    beams,
    hilbert,
    PUMPS,
    packets,
    calibration,
    noise,
    hi,
)
from flow_residual import P, SM

STARTS = [0, 64, 384, 512, 640]


def cache(folder, p, start):
    if start == 640:
        prepare(folder, p, start)
    im, raw, e, fs, c, fc = acquire(folder, p, start >= 384, start)
    u, _ = beams(hilbert(raw, axis=1), e, fs, c, 0)
    np.save(folder / f"long{p}_{start}.npy", u)
    print(p, start, u.shape, flush=True)


import torch
from torch import nn

TAGS = ["Position", "Direct", "ShortKD", "LongKD", "Teacher"]


def encoding(u):
    # Raw packet only. No temporal centring or normalisation across packets.
    if u.shape[:3] != (49, 9, 2) or u.shape[-1] not in [4, 16]:
        raise ValueError("IQ field")
    parts = []
    for lag in ([1, 2, 3] if u.shape[-1] == 4 else [1, 2, 3, 4, 6, 8]):
        a, b = u[..., lag:], u[..., :-lag]
        q = (a * b.conj()).sum((1, 3)) / np.sqrt(
            (abs(a) ** 2).sum((1, 3)) * (abs(b) ** 2).sum((1, 3))
        ).clip(1e-14)
        parts.extend([q.real, q.imag, abs(q)])
    f = np.concatenate(parts, 1)
    return np.c_[f, SM @ f, np.broadcast_to(f.mean(0), f.shape)]


def short(u):
    if u.shape != (49, 9, 2, 4):
        raise ValueError("Student requires exactly four echoes")
    return np.c_[P, P**2, P[:, 0] * P[:, 1], encoding(u)]


def example(u, j):
    x = short(u[..., 4 * j : 4 * j + 4])
    start = 16 * (j // 4)
    return x, np.c_[x, encoding(u[..., start : start + 16])]


def load(folder, p, start):
    rows = packets(dict(np.load(folder / f"res{p}_{start}.npz")))
    u = np.load(folder / f"long{p}_{start}.npy")
    for j, r in enumerate(rows):
        r["short"], r["long"] = example(u, j)
        r["window"] = start
    return rows


def stack(rows, tag):
    name = "long" if tag == "Teacher" else "short"
    x = np.concatenate([r[name] for r in rows])
    return x[:, :5] if tag == "Position" else x


def student_loss(mu, var, y, extra):
    # Negative log likelihood of the observed vector, up to constants.
    return (
        0.5 * ((var + extra).log() + (mu - y).square() / (var + extra)).sum(-1).mean()
    )


def distillation(mu, var, m, v):
    # Forward KL from a moment-matched diagonal Gaussian teacher.
    return 0.5 * ((var / v).log() + (v + (mu - m).square()) / var - 1).sum(-1).mean()


def fit(rows, tag, soft=None):
    x = stack(rows, tag)
    avg, sd = x.mean(0), x.std(0).clip(0.01)
    tensor = lambda v: torch.as_tensor(v, dtype=torch.float)
    X = tensor((x - avg) / sd)
    y = tensor(np.concatenate([r["y"] for r in rows]) / 50)
    cal = calibration(rows)
    extra = tensor(np.concatenate([noise(r, cal) for r in rows])[:, None] / 2500)
    ok = torch.where(tensor(np.concatenate([r["n"] for r in rows])) > 0)[0]
    if soft is not None:
        m, v = map(tensor, soft)
    models = []

    def params(net, z):
        a, b = net(z).chunk(2, -1)
        return a, 0.005 + nn.functional.softplus(b)

    for seed in [411, 412, 413]:
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(x.shape[1], 32),
            nn.Tanh(),
            nn.Linear(32, 16),
            nn.Tanh(),
            nn.Linear(16, 4),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=0.004)
        for it in range(225):
            i = ok[torch.randint(len(ok), (128,))]
            mu, var = params(net, X[i])
            loss = student_loss(mu, var, y[i], extra[i])
            if soft is not None:
                j = torch.randint(len(X), (128,))
                loss = 0.5 * (loss + distillation(*params(net, X[j]), m[j], v[j]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        models.append(net.requires_grad_(False))

    def predict(z):
        a, b = [
            torch.stack(t)
            for t in zip(*(params(net, tensor((z - avg) / sd)) for net in models))
        ]
        return a.mean(0).numpy(), (b.mean(0) + a.var(0, unbiased=False)).numpy()

    return predict


def crossfit(rows, teacher):
    # Each teacher sees exclusively the opposite 64-pulse training half.
    result = [np.empty((len(rows) * 49, 2)) for _ in range(2)]
    for s in [0, 64]:
        train = [r for r in rows if r["window"] != s]
        test = [r for r in rows if r["window"] == s]
        ids = np.repeat([r["window"] == s for r in rows], 49)
        assert not {r["window"] for r in train}.intersection({s})
        for dest, v in zip(result, fit(train, teacher)(stack(test, teacher))):
            dest[ids] = v
    return result


def score(rows, tag, fn, cal, shift=0):
    x = stack(rows, tag)
    m, v = fn(np.roll(x, 49 * shift, axis=0))
    y = np.concatenate([r["y"] for r in rows])
    n = np.concatenate([r["n"] for r in rows])
    var = 2500 * v + np.concatenate([noise(r, cal) for r in rows])[:, None]
    e = 50 * m - y
    local = []
    packet = []
    for a, b in zip(np.split(e, len(rows)), np.split(n, len(rows))):
        q = a[b > 0]
        if len(q):
            local.extend(q - q.mean(0))
            packet.append(float((q * q).sum(1).mean()))
    e = e[n > 0]
    var = var[n > 0]
    rmse = lambda q: float(np.sqrt(np.mean(np.sum(np.square(q), 1))))
    return dict(
        count=len(e),
        rmse=rmse(e),
        local=rmse(local),
        coverage=np.mean(abs(e) <= 1.281551566 * np.sqrt(var), 0).tolist(),
        nll=float(0.5 * np.mean(np.log(2 * np.pi * var) + e * e / var)),
        mse=packet,
    )


def run(folder):
    torch.set_num_threads(1)
    data = {(p, s): load(folder, p, s) for p in PUMPS for s in STARTS}
    out = {}
    for left in [None] + PUMPS:
        train = sum([data[p, s] for p in PUMPS if p != left for s in [0, 64]], [])
        cal = calibration(train)
        sub = out.setdefault("Represented" if left is None else "Excluded", {})
        for tag in TAGS:
            soft = (
                crossfit(train, "Teacher" if tag == "LongKD" else "Direct")
                if tag.endswith("KD")
                else None
            )
            fn = fit(train, tag, soft)
            for p in (PUMPS if left is None else [left]):
                r = sub.setdefault(p, {})[tag] = {
                    s: score(data[p, s], tag, fn, cal) for s in STARTS[2:]
                }
                if tag == "LongKD":
                    r["shift"] = score(data[p, 640], tag, fn, cal, 8)
                print(left, p, tag, r[640]["rmse"], flush=True)
    (hi.OUT / "distilled_iq.json").write_text(json.dumps(out, allow_nan=False))
    plot(out)


def plot(out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for a, r, metric, title in zip(
        ax,
        [out["Represented"], out["Excluded"], out["Excluded"]],
        ["rmse", "rmse", "local"],
        ["A   Represented pump", "B   Excluded pump", "C   Excluded, centred"],
    ):
        for k, m, c in zip(
            TAGS, "o^v+s", ["#65737e", "#a86545", "#36599a", "#007968", "#965079"]
        ):
            a.plot(
                PUMPS, [r[p][k][640][metric] for p in PUMPS], marker=m, color=c, label=k
            )
        a.set(xticks=PUMPS, xlabel="Pump voltage (V)", ylabel="Vector RMSE (mm/s)")
        a.set_title(title, loc="left", weight="bold", fontsize=11)
        a.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(hi.OUT / "distilled_iq.png", dpi=165)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    if "--prepare" in sys.argv:
        for p in PUMPS:
            for s in STARTS:
                cache(folder, p, s)
    run(folder)
