"""Beamform acquisitions 3 and 4 of mouse 16 for paired evaluation using the SB-ULM-tracking reader."""

from pathlib import Path
import sys
import numpy as np

LATER = {3: 171179204129, 4: 168038933676}


def main(folder):
    import h5py, hdf5plugin
    from sbulm.mouse_iq import RangeReader, SIZES, beamform

    for number, size in LATER.items():
        file = folder / f"iq16_acq{number}.npy"
        if file.exists():
            continue
        # Keep both the cache and the object size separate from acquisition 1.
        key = f"16_acq{number}"
        SIZES[key] = size
        r = RangeReader(folder / f"cache{key}", key)
        r.url = (
            "https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/"
            f"ulmshare/data/mouse_16_acquisition_{number}_zea.hdf5"
        )
        with h5py.File(r) as f:
            t = f["tracks/track_0"]
            a = t["data/raw_data"]
            off = a.id.get_chunk_info_by_coord((95, 0, 0, 0, 0))
            r.warm(0, off.byte_offset + off.size)
            movie = beamform(t, f["probe/probe_geometry"][:, 0])
            assert movie.shape == (200, 200, 96) and np.isfinite(movie).all()
            np.save(file, movie)
            print(file, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
