"""Read co-registered Waterloo vector fields for evaluation only."""

from external_iq import RangeReader, Path, sys, h5py, np


def main(folder, key):
    r = RangeReader(folder / key, key)
    r.url = f"https://huggingface.co/datasets/nvidia/Open-H-RF/resolve/main/waterloo-carotid/data/{key}.hdf5"
    with h5py.File(r) as f:
        d = f["tracks/track_0/data"]
        print(list(d), flush=True)
        for k in ["vector_velocity_x", "vector_velocity_z", "power_doppler"]:
            print(k, list(d[k]) if hasattr(d[k], "keys") else d[k], flush=True)
            a = d[k + "/values"]
            print(
                a.shape, a.chunks, a.id.get_chunk_info_by_coord((0, 0, 0)), flush=True
            )
            v = a[[32, 64, 80], 55:265, 65:316]
            print(np.nanmin(v), np.nanmax(v), np.isfinite(v).mean(), flush=True)
            np.save(folder / (key + k + ".npy"), v)
            if k.endswith("_x"):
                co = d[k + "/coordinates"][55:265, 65:316]
                print(co.shape, co[0, 0], co[-1, -1], flush=True)
                np.save(folder / (key + "coords.npy"), co)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
