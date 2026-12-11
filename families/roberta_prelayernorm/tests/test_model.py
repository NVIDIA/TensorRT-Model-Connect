# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Refuse incompatible encoder graphs before compiling a checkpoint."""

import pytest

from families.roberta_prelayernorm.model import checkpoint_vocabulary_id, validate_config


def configuration():
    return {"model_type": "roberta-prelayernorm",
            "architectures": ["RobertaPreLayerNormForMaskedLM"],
            "hidden_size": 32, "num_attention_heads": 4, "max_position_embeddings": 66}


@pytest.mark.parametrize("key,value", [("hidden_act", "gelu_new"),
    ("position_embedding_type", "relative_key"), ("is_decoder", True),
    ("add_cross_attention", True)])
def test_different_dataflow_is_rejected(key, value):
    with pytest.raises(NotImplementedError):
        validate_config({**configuration(), key: value}, 16)


@pytest.mark.parametrize("length", [0, 1, 65, 512])
def test_profile_cannot_outgrow_position_table(length):
    with pytest.raises(ValueError, match="sequence length"):
        validate_config(configuration(), length)


def test_hidden_geometry_must_match_head_count():
    with pytest.raises(ValueError, match="divisible"):
        validate_config({**configuration(), "num_attention_heads": 3}, 16)



def test_snapshot_vocabulary_and_local_declaration(tmp_path):
    revision = "ab" * 20
    snapshot = tmp_path / "models--publisher--checkpoint" / "snapshots" / revision
    assert checkpoint_vocabulary_id(snapshot, {}) == f"publisher/checkpoint@{revision}"
    assert checkpoint_vocabulary_id(tmp_path, {"vocabulary_id": "local-vocab"}) == "local-vocab"
    with pytest.raises(ValueError, match="pinned Hub snapshot"):
        checkpoint_vocabulary_id(tmp_path, {})
