"""Select two archive echoes using two recent echoes and forecast four future IQ frames."""

from pathlib import Path
import itertools, json, sys, math
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
from optical_resolution import TRAIN, TEST, PUMPS, iq
from ensemble64 import prepare

PAIRS = list(itertools.combinations([0, 4, 8, 10, 12, 13], 2))
INDEX = torch.tensor([[i, j, 14, 15] for i, j in PAIRS])
SEEDS = [771, 772, 773]


def segments(u):
    # Three disjoint 20-frame episodes per 64-frame window. Site is
    # the decision unit, with both receive views and nine spatial samples.
    a = torch.as_tensor(u, dtype=torch.cfloat)
    v = torch.stack([a[..., i : i + 20] for i in [0, 20, 40]]).reshape(-1, 18, 20)
    return v / v[..., 14:16].abs().square().mean((1, 2), keepdim=True).sqrt().clamp_min(
        1e-8
    )


def data(root):
    out = {}
    for p in PUMPS:
        for k in TRAIN + TEST:
            f = root / f"ensemble{p}_{k}.npz"
            if not f.exists():
                prepare(root, p, k)
            out[p, k] = segments(np.load(f)["u"])
    return out


def summary(v):
    a = v.reshape(len(v), 9, 2, -1).transpose(1, 2)
    gram = a.transpose(-1, -2) @ a.conj() / 9
    return torch.view_as_real(gram).flatten(1).asinh()


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(66, 48),
            nn.SiLU(),
            nn.Linear(48, 32),
            nn.SiLU(),
            nn.Linear(32, 42),
        )

    def forward(self, v, action):
        idx = INDEX[action]
        x = v[torch.arange(len(v))[:, None], :, idx].transpose(1, 2)
        f = torch.cat([summary(x), (15 - idx[:, :2]) / 15], 1)
        p = self.net(f)
        weights = torch.view_as_complex(p[:, :32].reshape(-1, 4, 4, 2).contiguous())
        mu = x[:, :, -1:] + 0.25 * x @ weights
        l = torch.zeros(len(x), 4, 4)
        l[:, range(4), range(4)] = nn.functional.softplus(p[:, 32:36]) + 0.025
        i, j = torch.tril_indices(4, 4, -1)
        l[:, i, j] = 0.5 * p[:, 36:]
        return mu, l


def sample(mu, L, number):
    noise = torch.randn((len(mu), number, *mu.shape[1:]), dtype=mu.dtype)
    return mu[:, None] + noise @ L[:, None].transpose(-1, -2).to(mu.dtype)


def scores(model, v, actions):
    mu, L = model(v[..., :16], actions)
    e = v[..., 16:20] - mu
    a = torch.view_as_real(e).permute(0, 2, 1, 3).reshape(len(v), 4, -1)
    w = torch.linalg.solve_triangular(L, a, upper=False)
    nll = (
        w.square().sum((1, 2)) / 72
        + 2 * L.diagonal(dim1=1, dim2=2).log().mean(1)
        + math.log(math.pi)
    ) / math.log(2)
    sq = e.abs().square()
    covered = sq < math.log(10) * L.square().sum(2)[:, None]
    return torch.stack(
        [nll, sq.mean((1, 2)), covered.float().mean((1, 2)), *sq.mean(1).unbind(1)], 1
    )


def gate():
    return nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, len(PAIRS)))


def choose(policy, pilot):
    if pilot.shape[-1] != 2:
        raise ValueError("two pilot frames required")
    return policy(summary(pilot)).argmax(1)


@torch.no_grad()
def all_scores(model, v):
    return torch.stack(
        [scores(model, v, torch.full((len(v),), i)) for i in range(len(PAIRS))], 1
    )


def fit(v, seed):
    torch.manual_seed(seed)
    model = Forecaster()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for _ in range(450):
        batch = v[torch.randint(len(v), (128,))]
        loss = scores(model, batch, torch.randint(len(PAIRS), (len(batch),)))[
            :, 0
        ].mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2)
        opt.step()
    # Full-information gate training. Only two pilot frames enter the gate.
    loss = all_scores(model, v)[:, :, 0]
    best = int(loss.mean(0).argmin())
    x = summary(v[..., 14:16])
    policy = gate()
    opt = torch.optim.AdamW(policy.parameters(), lr=0.008)
    # Robust regression to relative log loss, minimizing absolute deviations.
    q = -(loss - loss.mean(1, keepdim=True)).clamp(-1, 1)
    for _ in range(180):
        obj = (policy(x) - q).square().mean()
        opt.zero_grad()
        obj.backward()
        opt.step()
    return model.eval(), policy.eval(), best


@torch.no_grad()
def evaluate(v, model, policy, best):
    a = choose(policy, v[..., 14:16])
    table = all_scores(model, v)
    i = torch.arange(len(v))
    # Rotate decisions across 49 sites within each episode. Preserve
    # the number of times each pair is requested.
    shifts = torch.stack(
        [table[i, a.reshape(-1, 49).roll(k, 1).flatten()].mean(0) for k in range(49)]
    )
    methods = dict(
        Recent=table[:, -1].mean(0),
        Fixed=table[:, best].mean(0),
        Adaptive=shifts[0],
        Shifted=shifts[1:].mean(0),
        Uniform=table.mean((0, 1)),
        Oracle=table[i, table[:, :, 0].argmin(1)].mean(0),
    )
    return dict(
        scores={k: x.tolist() for k, x in methods.items()},
        counts=a.bincount(minlength=len(PAIRS)).tolist(),
        shifts=shifts[:, 0].tolist(),
        persistence=float((v[..., 16:] - v[..., 15:16]).abs().square().mean()),
    )


def run(root):
    torch.set_num_threads(1)
    bank = data(root)
    rows = []
    for p in PUMPS:
        v = torch.cat([bank[q, k] for q in PUMPS if q != p for k in TRAIN])
        for seed in SEEDS:
            model, policy, best = fit(v, seed)
            for k in TEST:
                r = evaluate(bank[p, k], model, policy, best)
                rows.append(dict(pump=p, start=k, seed=seed, best=best, **r))
                print(
                    p,
                    seed,
                    k,
                    best,
                    [round(u[0], 4) for u in r["scores"].values()],
                    flush=True,
                )
    obj = dict(
        pairs=PAIRS,
        fields=["bits", "mse", "coverage", "mse1", "mse2", "mse3", "mse4"],
        rows=rows,
    )
    (iq.OUT / "future_echo.json").write_text(json.dumps(obj, allow_nan=False))
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for j, (tag, c) in enumerate(
        zip(
            ["Recent", "Fixed", "Adaptive", "Shifted"],
            ["#687b9a", "#b47648", "#007867", "#97507b"],
        )
    ):
        x = np.array([r["scores"][tag] for r in rows])
        base = np.array([r["scores"]["Recent"] for r in rows])
        gain = (base - x)[:, 0].reshape(3, -1).mean(1)
        ax[0].bar(np.arange(3) + 0.2 * (j - 1.5), gain, 0.19, color=c, label=tag)
        ax[1].plot([4, 8, 12, 16], x[:, 3:].mean(0), "o-", color=c, label=tag)
    counts = np.array([r["counts"] for r in rows]).sum(0)
    ax[2].bar(np.arange(len(counts)), counts / counts.sum() * 100, color="#007867")
    ax[2].set(
        title="Selected pair (%)",
        xticks=range(15),
        xticklabels=[f"{15-i},{15-j}" for i, j in PAIRS],
        xlabel="Lags before last input (echoes)",
    )
    ax[2].tick_params(axis="x", labelrotation=70, labelsize=8)
    ax[0].axhline(0, color="#444444", lw=0.8)
    ax[0].set(
        title="Gain over recent (bits per IQ)",
        xticks=range(3),
        xticklabels=PUMPS,
        xlabel="Held-out pump",
    )
    ax[1].set(
        title="Scaled IQ squared error",
        xticks=[4, 8, 12, 16],
        xlabel="Forecast horizon (ms)",
    )
    for b in ax:
        b.spines[["top", "right"]].set_visible(False)
    fig.legend(
        *ax[1].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )
    fig.savefig(iq.OUT / "future_echo.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
