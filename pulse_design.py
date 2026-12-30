"""Cross-fit the four acquisition times against future IQ and optical velocities."""

import itertools, sys, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from future_echo import TRAIN, TEST, PUMPS, iq, prepare
from registered_flow import positions

TIMES = np.array([(*i, 15) for i in itertools.combinations(range(15), 3)])
RATE = 0.01  # bit per IQ per mm/s
PAIRS = np.array(list(itertools.combinations(range(4), 2)))


def episodes(data):
    u = data["u"]
    # Pilot normalization uses the last acquired frame only for every design.
    v = np.stack([u[..., i : i + 20] for i in (0, 20, 40)]).reshape(-1, 9, 2, 20)
    v = v / np.sqrt((abs(v[..., 15]) ** 2).mean((1, 2))).clip(1e-8)[:, None, None, None]
    ok = data["ok"][[3, 8, 13]]
    y = data["vel"][[3, 8, 13]]
    count = ok.sum(1)
    target = (y * ok[..., None]).sum(1) / count.clip(1)[..., None]
    return v, np.tile(positions(), (3, 1)), target.reshape(-1, 2), count.ravel() >= 2


def pool(rows):
    v, pos, y, valid = map(np.concatenate, zip(*rows))
    # Sufficient statistics. Only the chosen columns enter the model.
    a = v.reshape(-1, 20)
    g = a.conj().T @ a / len(a)
    x = v[valid, :, :, :16].transpose(0, 2, 1, 3)
    x = x / np.linalg.norm(x, axis=2, keepdims=True).clip(1e-8)
    c = x.conj().swapaxes(2, 3) @ x
    return g, c, pos[valid], y[valid]


def acoustic(train, test, idx):
    # Complex multivariate ridge with one joint four-frame residual law.
    design = np.eye(20, dtype=complex)[idx]
    future = np.eye(20, dtype=complex)[:, 16:]
    b = np.linalg.solve(
        design @ train @ design.swapaxes(1, 2) + 0.02 * np.eye(4),
        design @ train @ future,
    )
    e = future - design.swapaxes(1, 2) @ b

    def error(g):
        return e.conj().swapaxes(1, 2) @ g @ e

    cov = error(train) + 0.001 * np.eye(4)
    err = error(test)
    ll = (
        np.linalg.slogdet(cov)[1]
        + np.trace(np.linalg.solve(cov, err), axis1=1, axis2=2).real
    ) / 4
    return (ll + np.log(np.pi)) / np.log(2), np.trace(err, axis1=1, axis2=2).real / 4


def features(c, pos, idx):
    i, j = idx[:, PAIRS[:, 0]], idx[:, PAIRS[:, 1]]
    a = c[:, :, i, j].transpose(2, 0, 1, 3).reshape(len(idx), len(c), 12)
    return np.concatenate(
        [a.real, a.imag, np.broadcast_to(pos, (len(idx), *pos.shape))], 2
    )


def assess(train, test):
    bits, mse = acoustic(train[0], test[0], TIMES)
    err = []
    for idx in np.array_split(TIMES, 16):
        a, b = [features(d[1], d[2], idx) for d in (train, test)]
        m = a.mean(1, keepdims=True)
        s = a.std(1, keepdims=True).clip(0.01)
        a = (a - m) / s
        b = (b - m) / s
        y = train[-1]
        w = np.linalg.solve(
            a.transpose(0, 2, 1) @ a + 0.2 * len(y) * np.eye(a.shape[2]),
            a.transpose(0, 2, 1) @ (y - y.mean(0)),
        )
        pred = y.mean(0) + b @ w
        err.extend(np.sqrt(((pred - test[-1]) ** 2).sum(2).mean(1)))
    return np.column_stack([bits, err, mse])


def select(cv, rate=RATE):
    q = cv[:, 0] + rate * cv[:, 1]
    return dict(
        Recent=len(TIMES) - 1,
        Even=int(np.flatnonzero((TIMES == [0, 5, 10, 15]).all(1))[0]),
        IQ=int(cv[:, 0].argmin()),
        Velocity=int(cv[:, 1].argmin()),
        Joint=int(q.argmin()),
    )


def run(root):
    bank = {}
    for p in PUMPS:
        for k in TRAIN + TEST:
            f = root / f"ensemble{p}_{k}.npz"
            if not f.exists():
                prepare(root, p, k)
            bank[p, k] = episodes(np.load(f))
    source = {p: pool([bank[p, k] for k in TRAIN]) for p in PUMPS}
    rows = []
    for p in PUMPS:
        a, b = [q for q in PUMPS if q != p]
        cv = (assess(source[a], source[b]) + assess(source[b], source[a])) / 2
        choice = select(cv)
        train = pool([bank[q, k] for q in [a, b] for k in TRAIN])
        test = pool([bank[p, k] for k in TEST])
        metrics = assess(train, test)
        print(p, len(test[-1]), flush=True)
        for tag, i in choice.items():
            print(tag, TIMES[i], metrics[i], flush=True)
        rows.append(
            dict(
                pump=p,
                n=len(test[-1]),
                choice=choice,
                cv=cv.tolist(),
                test=metrics.tolist(),
                sensitivity=[
                    select(cv, k)["Joint"] for k in [0.0025, 0.005, 0.01, 0.02, 0.04]
                ],
            )
        )
    obj = dict(
        indices=TIMES.tolist(), rate=RATE, fields=["bits", "rmse", "mse"], rows=rows
    )
    (iq.OUT / "pulse_design.json").write_text(json.dumps(obj, allow_nan=False))
    plot(rows)


def plot(rows):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    colors = ["#617895", "#ca8244", "#84577b", "#3785a5", "#00705e"]
    for b, r in zip(ax, rows):
        v = np.asarray(r["test"])
        b.scatter(v[:, 0], v[:, 1], s=7, color="#bdcbd3", alpha=0.6)
        for j, (tag, i) in enumerate(r["choice"].items()):
            b.scatter(
                *v[i, :2],
                s=75 - j * 10,
                marker=["s", "^", "v", "D", "o"][j],
                color=colors[j],
                label=tag,
            )
        b.set_title(f"Pump {r['pump']}  ·  {r['n']} targets")
        b.set_xlabel("Future loss (bits / IQ)")
        b.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Optical velocity RMSE (mm/s)")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=5,
        frameon=False,
    )
    fig.savefig(iq.OUT / "pulse_design.png", dpi=150)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
