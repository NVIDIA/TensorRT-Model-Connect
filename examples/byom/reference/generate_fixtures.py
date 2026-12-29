#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a deterministic safetensors checkpoint and FP32 input for examples/byom."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

WEIGHT = np.array(
    [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, -1.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ],
    dtype=np.float32,
)
BIAS = np.array([1.0, -1.0, 0.0], dtype=np.float32)
INPUT = np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float32)


def generate_fixtures(output_dir: Path) -> None:
    checkpoint = output_dir / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)
    config = {
        "model_type": "private_linear_forecast",
        "context_length": 4,
        "prediction_length": 3,
        "input_channels": 1,
    }
    (checkpoint / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    save_file({"proj.weight": WEIGHT, "proj.bias": BIAS}, str(checkpoint / "model.safetensors"))
    (output_dir / "input.f32").write_bytes(INPUT.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate BYOM private_forecast fixtures")
    parser.add_argument("--output-dir", type=Path, required=True)
    generate_fixtures(parser.parse_args().output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
