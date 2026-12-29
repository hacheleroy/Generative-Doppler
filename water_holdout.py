"""Public range reads for four additional Open-H-RF Waterloo carotid recordings."""

from pathlib import Path
import sys
from external_iq import SIZES, RangeReader, h5py
from water_beams import beams
from water_maps import main as extract
from concurrent.futures import ThreadPoolExecutor

FILES = {
    "Acq2": 76099044253,
    "Acq3": 76309631346,
    "Acq10": 76152516054,
    "Acq20": 76131811094,
}


def prepare(root, key):
    SIZES.update(FILES)
    r = RangeReader(root / key, key)
    r.url = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/waterloo-carotid/data/{key}.hdf5"
    chunks = set()
    with h5py.File(r) as f:
        d = f["tracks/track_0/data"]
        for name in ["vector_velocity_x", "vector_velocity_z", "power_doppler"]:
            a = d[name + "/values"]
            print(key, name, a.shape, a.chunks, flush=True)
            for i in range(55 // a.chunks[1] * a.chunks[1], 265, a.chunks[1]):
                for j in range(65 // a.chunks[2] * a.chunks[2], 316, a.chunks[2]):
                    q = a.id.get_chunk_info_by_coord((32, i, j))
                    chunks.update(
                        [
                            q.byte_offset // 4194304,
                            (q.byte_offset + q.size - 1) // 4194304,
                        ]
                    )
        a = d["raw_data"]
        info = a.id.get_chunk_info_by_coord((95, 0, 0, 0, 0))
        assert info.byte_offset + info.size < 150000000
        chunks.update(range(1 + (info.byte_offset + info.size) // 4194304))
    print(key, len(chunks), flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(r.chunk, sorted(chunks)))
    extract(root, key)
    beams(root, key)
    print(key, "ready", flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:] or FILES:
        prepare(Path(sys.argv[1]), key)
