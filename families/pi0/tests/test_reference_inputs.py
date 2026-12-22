# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from families.pi0.reference.inputs import records


def test_pi0_koch_inputs_produce_six_valid_control_chunk_requests():
    recs = records(6)
    assert len(recs) == 6
    first = recs[0]["request"]
    assert len(first["images"]) == 2
    assert len(first["state"]) == 6
    assert len(first["noise"]) == 50 * 32
    assert isinstance(first["prompt"], str) and first["prompt"]
