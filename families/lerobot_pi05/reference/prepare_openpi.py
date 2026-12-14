# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared OpenPI reference preparation: stages the PaliGemma tokenizer and one policy's pinned
``norm_stats.json`` under ``<environment>/trtmc-reference/openpi-stats/<policy>/``."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from families.lerobot_pi05.openpi import POLICIES  # noqa: E402
from families.lerobot_pi05.reference.prepare import main as prepare_tokenizer  # noqa: E402

OPENPI_STATS_ROOT = Path(sys.prefix) / "trtmc-reference" / "openpi-stats"


def prepare_policy(policy_name: str) -> int:
    if policy_name not in POLICIES:
        raise ValueError(f"unsupported OpenPI policy: {policy_name}")
    prepare_tokenizer()
    policy = POLICIES[policy_name]
    stats_path = OPENPI_STATS_ROOT / policy_name / "norm_stats.json"
    if not stats_path.is_file():
        url = (
            "https://storage.googleapis.com/openpi-assets/checkpoints/"
            + policy.stats_subdir + "/norm_stats.json?generation=" + policy.stats_generation
        )
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=600) as response:
            data = response.read()
        parsed = json.loads(data)
        if not isinstance(parsed.get("norm_stats"), dict):
            raise RuntimeError(f"invalid openpi norm_stats payload from {url}")
        partial = stats_path.with_suffix(".json.tmp")
        partial.write_bytes(data)
        partial.rename(stats_path)
    return 0
