# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DLRMv3 structured-ranking inputs: 20 seeded batches produced by
families.hstu.reference.example_inputs and serialized as typed binary feature files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

FAMILY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(FAMILY.parents[2]))

DTYPE_NAMES = {
    np.dtype("float32"): "float32",
    np.dtype("int32"): "int32",
    np.dtype("int64"): "int64",
}


def main() -> int:
    from families.hstu.config import Config, ServingProfile
    from families.hstu.reference import example_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    config = Config(serving=ServingProfile(history_length=512, candidates=128))
    records = []
    for seed in range(arguments.count):
        sample = example_inputs(config, batch=1, seed=seed)
        features = []
        for name, array in sample.items():
            dtype = np.dtype(array.dtype).newbyteorder("<")
            contiguous = np.ascontiguousarray(array, dtype=dtype)
            path = arguments.output / f"{name}-{seed:05d}.bin"
            path.write_bytes(contiguous.tobytes())
            features.append({
                "name": name,
                "type": DTYPE_NAMES[np.dtype(array.dtype)],
                "shape": [int(dim) for dim in contiguous.shape],
                "values_path": str(path),
            })
        records.append({
            "id": f"dlrmv3-ranking/{seed}",
            "cluster": f"dlrmv3-ranking/{seed}",
            "request": {"features": features, "batch_size": 1},
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
