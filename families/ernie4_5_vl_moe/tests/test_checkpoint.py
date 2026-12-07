# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint packing tests with distinguishable expert banks."""

import numpy as np
import pytest

from families.ernie4_5_vl_moe.checkpoint import pack_expert_bank


def source_weight(expert, projection):
    width = 2
    middle = 3 if expert < 2 else 1
    shape = (width, middle) if projection == "down_proj" else (middle, width)
    # The upper half of a float32 word is the stored BF16 representation.
    base = {"gate_proj": 0x3F80, "up_proj": 0x4000, "down_proj": 0x4040}[projection]
    return np.full(shape, base + expert, dtype=np.uint16)


def read_weight(name):
    parts = name.split(".")
    return source_weight(int(parts[-3]), parts[-2])


@pytest.mark.parametrize(("offset", "middle"), [(0, 3), (2, 1)])
def test_expert_bank_keeps_bf16_bits_and_modality_offset(offset, middle):
    bank = pack_expert_bank(read_weight, "model.layers.1.mlp.experts", offset, 2, 2, middle)

    assert bank.gate_up.shape == (2, 2 * middle, 2)
    assert bank.down.shape == (2, 2, middle)
    assert bank.gate_up.dtype == bank.down.dtype == np.dtype(np.uint16)
    for local in range(2):
        actual = local + offset
        np.testing.assert_array_equal(bank.gate_up[local, :middle], source_weight(actual, "gate_proj"))
        np.testing.assert_array_equal(bank.gate_up[local, middle:], source_weight(actual, "up_proj"))
        np.testing.assert_array_equal(bank.down[local], source_weight(actual, "down_proj"))


def test_expert_bank_does_not_narrow_fp32_as_integer_bits():
    def read_fp32(name):
        return read_weight(name).astype(np.float32)

    with pytest.raises(ValueError, match="gate_proj.weight.*BF16"):
        pack_expert_bank(read_fp32, "model.layers.1.mlp.experts", 0, 2, 2, 3)


def test_expert_bank_rejects_cross_modality_shapes():
    with pytest.raises(ValueError, match="experts.2.gate_proj.weight"):
        pack_expert_bank(read_weight, "model.layers.1.mlp.experts", 2, 2, 2, 3)
