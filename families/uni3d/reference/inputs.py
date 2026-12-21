# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uni3D-B synthetic point-cloud inputs: 20 deterministic 10000x6 colored point clouds
matching families/uni3d/tests/test_e2e.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _synthetic_cloud(seed: int, count: int = 10000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    body = count * 4 // 5
    angle = rng.uniform(0, 2 * np.pi, body)
    height = rng.uniform(-1.0, 1.0, body)
    cylinder = np.stack([0.6 * np.cos(angle), 0.6 * np.sin(angle), height], axis=1)
    u, v = rng.uniform(0, 2 * np.pi, (2, count - body))
    ring = np.stack([
        0.6 + (0.35 + 0.08 * np.cos(v)) * np.cos(u),
        0.08 * np.sin(v),
        (0.35 + 0.08 * np.cos(v)) * np.sin(u),
    ], axis=1)
    xyz = np.concatenate([cylinder, ring]) + rng.normal(scale=0.005, size=(count, 3))
    xyz -= xyz.mean(axis=0)
    xyz /= np.linalg.norm(xyz, axis=1).max()
    rgb = np.clip(0.5 + 0.4 * xyz[:, [2, 0, 1]], 0.0, 1.0)
    return np.ascontiguousarray(np.concatenate([xyz, rgb], axis=1), dtype="<f4")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in range(arguments.count):
        cloud = _synthetic_cloud(seed, 10000)
        path = arguments.output / f"cloud-{seed:05d}.f32"
        path.write_bytes(cloud.tobytes())
        records.append({
            "id": f"uni3d-cloud/{seed}",
            "cluster": f"uni3d-cloud/{seed}",
            "request": {"points_path": str(path), "num_points": 10000, "input_dim": 6},
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
