"""Check same-modality calibration on a separate mouse with no local adjustment."""

import sys, json
from pathlib import Path
import numpy as np
from transfer_calibration import (
    records,
    features,
    target,
    fit,
    draw,
    calibration,
    OUT,
    scale,
    multiplier,
    residuals,
    split,
)


def main(cache, mice):
    tubes, animal, test = records(cache, mice)
    data = np.vstack([tubes, animal])
    unseen = np.load(mice / "iq13.npy")[4::8, 4::8, :96].reshape(-1, 32).astype(complex)
    rows = {}
    for seed in range(771, 774):
        model = fit(features(data[:, :4]), target(data), seed)
        ref = []
        for name in ["Mouse 11", "Mouse 12"]:
            y = test[name]
            sel, _ = split(name, len(y))
            y = y[sel]
            s = draw(model, features(y[:, :4]), np.random.default_rng(413))
            ref.append(residuals(s, target(y)))
        k = multiplier(np.concatenate(ref))
        frozen = draw(model, features(unseen[:, :4]), np.random.default_rng(413))
        adjusted = scale(frozen, k)
        p = target(unseen)
        rows[seed] = dict(
            scale=k, Frozen=calibration(frozen, p), Transfer=calibration(adjusted, p)
        )
        print(seed, rows[seed], flush=True)
    (OUT / "heldout13.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
