# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare both the FP32 BEVFusion reference directory and the ModelOpt FP8 calibrated checkpoint."""

from pathlib import Path
import sys

FAMILY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FAMILY.parents[1]))


def main() -> None:
    from families.bevfusion.calibrate_fp8_scales import calibrate
    from families.bevfusion.tests.reference import prepare

    base_dir = Path(sys.prefix) / "trtmc-reference" / "bevfusion-bev"
    prepare(base_dir)
    fp8_dir = Path(sys.prefix) / "trtmc-reference" / "bevfusion-bev-fp8"
    fp8_ckpt = fp8_dir / "bevfusion-seg.pth"
    if not fp8_ckpt.is_file():
        fp8_dir.mkdir(parents=True, exist_ok=True)
        calibrate(base_dir, fp8_ckpt)


if __name__ == "__main__":
    main()
