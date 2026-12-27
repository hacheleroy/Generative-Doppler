"""Steered receive subapertures on two Waterloo common carotid acquisitions."""

from external_iq import RangeReader, Path, sys, h5py, np
from scipy.signal import hilbert


def grid():
    z, x = np.meshgrid(
        np.linspace(0.006, 0.026, 25), np.linspace(-0.012, 0.012, 25), indexing="ij"
    )
    return z.ravel(), x.ravel()


def beams(folder, key, start=0):
    r = RangeReader(folder / key, key)
    r.url = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/waterloo-carotid/data/{key}.hdf5"
    with h5py.File(r) as f:
        t = f["tracks/track_0"]
        s = t["scan"]
        fs, fc, c = [
            float(s[n][()])
            for n in ("sampling_frequency", "center_frequency", "sound_speed")
        ]
        ex = f["probe/probe_geometry"][:, 0].astype(float)
        end = start + (96 if start == 0 else 32)
        dt = s["time_to_next_transmit"][start:end].sum(1)
        assert np.allclose(dt, dt[0])
        z, x = [a[:, None] for a in grid()]
        out = []
        rows = []
        for k, a in enumerate(s["polar_angles"][:]):
            raw = hilbert(
                t["data/raw_data"][start:end, k, :, :, 0],
                axis=1,
            )
            tx = x * np.sin(a) + z * np.cos(a) - min(ex * np.sin(a))
            u = ((tx + np.hypot(x - ex, z)) / c - s["initial_times"][k]) * fs
            j = np.floor(u).astype(int)
            assert j.min() >= 0 and j.max() + 1 < raw.shape[1]
            for b in np.deg2rad([-10.0, 10.0]):
                q = (x - ex - z * np.tan(b)) / np.minimum(z / 3, 0.0096)
                ap = 0.5 + 0.5 * np.cos(np.pi * q.clip(-1, 1))
                ap /= ap.sum(1, keepdims=True)
                iq = sum(
                    np.einsum("tpc,pc->pt", raw[:, j + o, np.arange(len(ex))], ap * w)
                    for o, w in [(0, 1 - (u - j)), (1, u - j)]
                )
                out.append(iq)
                rows.append(
                    -2
                    * np.pi
                    * fc
                    * dt[0]
                    / c
                    * np.array([np.sin(a) + np.sin(b), np.cos(a) + np.cos(b)])
                )
        np.savez(
            folder / (key + (f"beams{start}.npz" if start else "beams.npz")),
            y=np.stack(out, 1),
            matrix=np.stack(rows),
        )


if __name__ == "__main__":
    for key in ["Acq0", "Acq1"]:
        beams(Path(sys.argv[1]), key, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
