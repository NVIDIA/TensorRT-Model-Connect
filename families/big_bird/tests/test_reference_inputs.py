# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path


def test_bigbird_reference_inputs_emit_square_blocked_attention_matrix():
    src = (Path(__file__).resolve().parents[1] / "reference" / "inputs.py").read_text(encoding="utf-8")
    assert '"blocked_attention": [0] * (64 * 64)' in src
