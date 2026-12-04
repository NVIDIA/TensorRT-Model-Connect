# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the BEVFusion model directory under ``<environment>/trtmc-reference/bevfusion-bev``:
the pinned upstream ``bevfusion-seg.pth`` checkpoint and reference modules."""

from pathlib import Path
import sys

FAMILY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FAMILY.parents[1]))


def main() -> None:
    from families.bevfusion.tests.reference import prepare

    destination = Path(sys.prefix) / "trtmc-reference" / "bevfusion-bev"
    prepare(destination)


if __name__ == "__main__":
    main()
