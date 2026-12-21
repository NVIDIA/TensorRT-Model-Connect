# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage the catalog's generated checkpoint in the qualification environment."""

import json
import sys
from pathlib import Path

import torch

from families.apertus.generated import generate_checkpoint


if __name__ == "__main__":
    manifest = Path(__file__).resolve().parents[1] / "tests/manifests/apertus-tiny-random-fp32.json"
    fixture = json.loads(manifest.read_text())["generated_checkpoint"]
    generate_checkpoint(fixture, Path(sys.argv[1]) / "trtmc-reference/apertus-tiny", torch)
