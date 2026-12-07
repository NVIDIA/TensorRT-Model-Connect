# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint packing tests with distinguishable expert banks."""

import json

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.ernie4_5_vl_moe.checkpoint import CheckpointWeights, pack_expert_bank


def source_weight(expert, projection):
    width = 2
    middle = 3 if expert < 2 else 1
    shape = (width, middle) if projection == "down_proj" else (middle, width)
    # The upper half of a float32 word is the stored BF16 representation.
    base = {"gate_proj": 0x3F80, "up_proj": 0x4000, "down_proj": 0x4040}[projection]
    return np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) + base + expert * 8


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
        np.testing.assert_array_equal(
            bank.gate_up[local, :middle], source_weight(actual, "gate_proj")
        )
        np.testing.assert_array_equal(
            bank.gate_up[local, middle:], source_weight(actual, "up_proj")
        )
        np.testing.assert_array_equal(bank.down[local], source_weight(actual, "down_proj"))


def test_expert_bank_does_not_narrow_fp32_as_integer_bits():
    def read_fp32(name):
        return read_weight(name).astype(np.float32)

    with pytest.raises(ValueError, match="gate_proj.weight.*BF16"):
        pack_expert_bank(read_fp32, "model.layers.1.mlp.experts", 0, 2, 2, 3)


def test_expert_bank_rejects_cross_modality_shapes():
    with pytest.raises(ValueError, match="experts.2.gate_proj.weight"):
        pack_expert_bank(read_weight, "model.layers.1.mlp.experts", 2, 2, 2, 3)


def write_shard(tmp_path, filename, dtype):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"expert": filename}})
    )
    save_file({"expert": np.array([1.5, -2], dtype=dtype)}, tmp_path / "model.safetensors")


def test_shard_reads_original_bf16(tmp_path):
    write_shard(tmp_path, "model.safetensors", ml_dtypes.bfloat16)
    with CheckpointWeights(tmp_path, {"expert": ("BF16", (2,))}) as weights:
        np.testing.assert_array_equal(weights["expert"].view(np.uint16), [0x3FC0, 0xC000])


@pytest.mark.parametrize(
    ("filename", "dtype", "msg"),
    [
        ("../model.safetensors", ml_dtypes.bfloat16, "Invalid ERNIE VL shard"),
        ("model.safetensors", np.float32, "expert requires BF16"),
    ],
)
def test_shard_rejects_invalid_filename_or_dtype(tmp_path, filename, dtype, msg):
    write_shard(tmp_path, filename, dtype)
    with (
        pytest.raises(ValueError, match=msg),
        CheckpointWeights(tmp_path, {"expert": ("BF16", (2,))}),
    ):
        pytest.fail("Invalid shard accepted")
