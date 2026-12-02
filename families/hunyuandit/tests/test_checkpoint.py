# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.hunyuandit.checkpoint import verify_config


def test_scheduler_config_rejects_a_different_prediction_contract():
    with pytest.raises(ValueError, match="prediction_type"):
        verify_config(
            "scheduler", {"prediction_type": "epsilon"}, {"prediction_type": "v_prediction"}
        )


def test_config_rejects_missing_and_mistyped_values():
    with pytest.raises(ValueError, match="learn_sigma"):
        verify_config("transformer", {"learn_sigma": 1}, {"learn_sigma": True})
    with pytest.raises(ValueError, match="learn_sigma"):
        verify_config("transformer", {}, {"learn_sigma": True})
    verify_config("transformer", {"learn_sigma": True}, {"learn_sigma": True})


def test_snapshot_rejects_wrong_embedding_shape_and_dtype(tmp_path):
    from contextlib import ExitStack

    import numpy as np
    from safetensors.numpy import save_file

    from families.hunyuandit.checkpoint import ComponentWeights

    model = tmp_path / "text_encoder"
    model.mkdir()
    save_file(
        {"embeddings.word_embeddings.weight": np.zeros((2, 2), dtype=np.float16)},
        model / "model.safetensors",
    )
    with ExitStack() as stack, pytest.raises(ValueError, match="expected F32"):
        ComponentWeights(stack, tmp_path, "text_encoder")


def test_vae_mid_block_attention_must_be_enabled():
    from families.hunyuandit.checkpoint import validate_optional_topology

    validate_optional_topology("vae/config.json", {})
    validate_optional_topology("vae/config.json", {"mid_block_add_attention": True})
    with pytest.raises(ValueError, match="VAE mid-block attention"):
        validate_optional_topology("vae/config.json", {"mid_block_add_attention": False})


def test_snapshot_rejects_duplicate_config_keys(tmp_path):
    from families.hunyuandit.checkpoint import validate_snapshot

    (tmp_path / "model_index.json").write_text(
        '{"_class_name":"AnotherPipeline","_class_name":"HunyuanDiTPipeline"}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate checkpoint configuration key '_class_name'"):
        validate_snapshot(tmp_path)
