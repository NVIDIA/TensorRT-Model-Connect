#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent NumPy reference verifier for the BYOM private_forecast example."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file


def verify(
    checkpoint_dir: Path, input_path: Path, actual_path: Path, *, atol: float, rtol: float
) -> dict[str, object]:
    tensors = load_file(str(checkpoint_dir / "model.safetensors"))
    x = np.frombuffer(input_path.read_bytes(), dtype=np.float32).reshape(1, 4)
    expected = (x @ tensors["proj.weight"].T + tensors["proj.bias"]).reshape(3)

    payload = json.loads(actual_path.read_text(encoding="utf-8"))
    if payload.get("shape") != [3, 1] or payload.get("horizon_steps") != [1, 2, 3]:
        raise ValueError(f"unexpected shape or horizon_steps: {payload!r}")
    actual = np.asarray(payload.get("values"), dtype=np.float64)
    if actual.shape != (3,) or not np.isfinite(actual).all():
        raise ValueError(f"invalid forecast values: {payload.get('values')!r}")

    ref = expected.astype(np.float64)
    abs_err = np.abs(actual - ref)
    rel_err = np.divide(
        abs_err,
        np.abs(ref),
        out=np.where(actual == 0.0, 0.0, np.inf),
        where=ref != 0.0,
    )
    max_abs_err = float(abs_err.max())
    max_rel_err = float(rel_err.max())
    if max_abs_err > atol or max_rel_err > rtol:
        raise ValueError(
            f"forecast mismatch: actual={actual.tolist()} expected={ref.tolist()} "
            f"(max_abs_err={max_abs_err}, max_rel_err={max_rel_err})"
        )
    return {
        "shape": [3, 1],
        "expected": ref.tolist(),
        "actual": actual.tolist(),
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify BYOM private_forecast JSON output")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()
    try:
        report = verify(args.checkpoint, args.input, args.actual, atol=args.atol, rtol=args.rtol)
    except Exception as exc:
        print(f"VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
