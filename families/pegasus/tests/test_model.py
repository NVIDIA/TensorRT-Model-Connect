# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pegasus-specific identity, position layout, and build boundary regressions."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.pegasus.model import build, load_weights, sinusoidal_positions, validate_config


def test_unique_pegasus_owner():
    family, support = resolve_family(ModelMetadata(
        config={"model_type": "pegasus", "architectures": ["PegasusForConditionalGeneration"]},
        model_index={}))
    assert family == "pegasus"
    assert support.tasks == ("text_generation",)
    assert support.default_precision == "fp32"


@pytest.mark.parametrize("width", [7, 8, 1024])
def test_positions_match_official_reference(width):
    from transformers.models.pegasus.modeling_pegasus import PegasusSinusoidalPositionalEmbedding
    embedding = PegasusSinusoidalPositionalEmbedding(16, width)
    np.testing.assert_array_equal(sinusoidal_positions(16, width), embedding.create_weight().numpy())
    table = sinusoidal_positions(16, width)
    np.testing.assert_array_equal(table[0, :(width + 1) // 2], 0)
    np.testing.assert_array_equal(table[0, (width + 1) // 2:], 1)


def test_reject_unsupported_profile_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "model.bundle", "pegasus", "text_generation", "fp32")
    for updates in ({"precision": "fp16"}, {"task": "encoding"}, {"quantization": "fp8"},
                    {"tensor_parallel_size": 2}, {"dynamic_kv_cache": True}, {"max_batch_size": 2}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **updates), None)


def test_legacy_checkpoint_serialization_and_tied_aliases(tmp_path):
    import torch

    embedding = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    torch.save({"model.shared.weight": embedding}, tmp_path / "pytorch_model.bin",
               _use_new_zipfile_serialization=False)
    weights = load_weights(tmp_path, {"vocab_size": 6, "d_model": 4})
    np.testing.assert_array_equal(weights["model.shared.weight"], embedding.numpy())
    np.testing.assert_array_equal(weights["lm_head.weight"], embedding.numpy())
    np.testing.assert_array_equal(weights["final_logits_bias"], np.zeros((1, 6)))


def test_reject_wrong_geometry_and_position_overflow(tmp_path):
    manifest = json.loads((Path(__file__).parent / "manifests/pegasus-xsum.json").read_text())
    assert len(manifest["hf_revision"]) == 40
    config = {"model_type": "pegasus", "d_model": 8, "vocab_size": 32, "encoder_layers": 1,
              "decoder_layers": 1, "encoder_attention_heads": 2, "decoder_attention_heads": 2,
              "encoder_ffn_dim": 16, "decoder_ffn_dim": 16, "max_position_embeddings": 8,
              "activation_function": "relu", "scale_embedding": True}
    assert validate_config({**config, "eos_token_id": 1})["eos_token_id"] == 1
    with pytest.raises(NotImplementedError, match="scaled token embeddings"):
        validate_config({key: value for key, value in config.items() if key != "scale_embedding"})
    for field in ("decoder_start_token_id", "eos_token_id", "pad_token_id"):
        for invalid in ([1], True, -1, config["vocab_size"]):
            with pytest.raises(ValueError, match=field):
                validate_config({**config, field: invalid})
    with pytest.raises(ValueError, match="heads must divide"):
        validate_config({**config, "encoder_attention_heads": 3})
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="position capacity"):
        build(BuildRequest(tmp_path, tmp_path / "out.bundle", "pegasus", "text_generation", "fp32",
                           max_sequence_length=9), None)
