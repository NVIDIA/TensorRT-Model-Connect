# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint contract tests for the Zamba v1 decoder."""

import json
from pathlib import Path

import pytest

from families.zamba.config import read_config, tensor_shapes


def checkpoint_config() -> dict:
    return json.loads(Path(__file__).with_name("config_zamba.json").read_text(encoding="utf-8"))


def test_zamba_v1_uses_tied_attention_and_distinct_mamba_weights():
    cfg = read_config(checkpoint_config(), 128)
    shapes = tensor_shapes(cfg)
    assert cfg.hybrid_layer_ids == (2, 7, 13, 19, 25, 31, 37, 43, 49, 55, 61, 67, 73)
    assert shapes["model.layers.2.shared_transf.self_attn.q_proj.weight"] == (7424, 7424)
    assert "model.layers.7.shared_transf.self_attn.q_proj.weight" not in shapes
    assert shapes["model.layers.7.mamba_decoder.mamba.x_proj_weight"] == (2, 264, 3712)
    assert shapes["model.layers.7.mamba_decoder.mamba.in_proj.weight"] == (14848, 3712)
    assert "lm_head.weight" not in shapes


@pytest.mark.parametrize("capacity", [False, 0, 4097])
def test_rejects_invalid_capacity(capacity):
    with pytest.raises(ValueError, match="max_sequence_length"):
        read_config(checkpoint_config(), capacity)


def test_rejects_noncausal_lm_head():
    raw = checkpoint_config()
    raw["architectures"] = ["ZambaForSequenceClassification"]
    with pytest.raises(ValueError, match="ZambaForCausalLM"):
        read_config(raw, None)
