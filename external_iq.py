"""Small range reads of ULMShare and Waterloo carotid data in Open-H-RF."""

from pathlib import Path
import sys
import numpy as np
import h5py, hdf5plugin
from sbulm.mouse_iq import SIZES, RangeReader, read

SIZES.update(
    {
        17: 168380169002,
        18: 178213661194,
        19: 183202428242,
        "Acq0": 75507021625,
        "Acq1": 75824308793,
    }
)


def water(folder, key):
    r = RangeReader(folder / key, key)
    r.url = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/waterloo-carotid/data/{key}.hdf5"
    with h5py.File(r) as f:
        t = f["tracks/track_0"]
        a = t["data/raw_data"]
        s = t["scan"]
        info = a.id.get_chunk_info_by_coord((95, 0, 0, 0, 0))
        assert info.byte_offset + info.size < 110000000
        print(
            key,
            s["time_to_next_transmit"][:4],
            s["t0_delays"][:, [0, -1]],
            s["transmit_origins"][:],
            flush=True,
        )
        r.warm(0, info.byte_offset + info.size)
        from scipy.signal import hilbert

        ex = f["probe/probe_geometry"][:, 0].astype(float)
        z, x = np.meshgrid(
            np.linspace(0.006, 0.026, 25), np.linspace(-0.012, 0.012, 25), indexing="ij"
        )
        z, x = z.reshape(-1, 1), x.reshape(-1, 1)
        ap = np.maximum(0, 1 - 2.5 * abs(x - ex) / z)
        ap /= ap.sum(1, keepdims=True)
        iq = 0
        for k, angle in enumerate(s["polar_angles"][:]):
            tx = x * np.sin(angle) + z * np.cos(angle) - np.min(ex * np.sin(angle))
            sample = (
                (tx + np.hypot(x - ex, z)) / s["sound_speed"][()]
                - s["initial_times"][k]
            ) * s["sampling_frequency"][()]
            j = np.floor(sample).astype(int)
            valid = (j >= 0) & (j + 1 < a.shape[2])
            assert valid[ap > 0].all()
            j = j.clip(0, a.shape[2] - 2)
            raw = hilbert(a[:96, k, :, :, 0], axis=1)
            for offset, w in [(0, 1 - (sample - j)), (1, sample - j)]:
                iq = iq + np.einsum(
                    "tpc,pc->pt", raw[:, j + offset, np.arange(len(ex))], ap * w
                )
        assert np.isfinite(iq).all()
        np.save(folder / f"{key}.npy", iq / 2)


if __name__ == "__main__":
    base = Path(sys.argv[1])
    key = sys.argv[2]
    if key.isdigit():
        np.save(base / f"iq{key}.npy", read(int(key), base))
    else:
        water(base, key)
