# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BEVFusion deterministic BEV spatial feature inputs: 20 seeded camera (80x128x128)
and lidar (256x128x128) float32 feature map pairs matching families/bevfusion/tests/inputs.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FEATURE_SPECS = (
    ("camera_bev", 80, 128, 128),
    ("lidar_bev", 256, 128, 128),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in range(arguments.count):
        rng = np.random.default_rng(seed)
        maps = []
        for name, channels, height, width in FEATURE_SPECS:
            arr = np.ascontiguousarray(rng.standard_normal((1, channels, height, width), dtype=np.float32), dtype="<f4")
            path = arguments.output / f"{name}-{seed:05d}.f32"
            path.write_bytes(arr.tobytes())
            maps.append({
                "name": name,
                "channels": channels,
                "height": height,
                "width": width,
                "values_path": str(path),
            })
        records.append({
            "id": f"bevfusion-bev/{seed}",
            "cluster": f"bevfusion-bev/{seed}",
            "request": {"feature_maps": maps},
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
