# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the OpenPI LIBERO reference environment (tokenizer + pi05_libero norm_stats.json)."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from families.lerobot_pi05.reference.prepare_openpi import prepare_policy  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(prepare_policy("pi05_libero"))
