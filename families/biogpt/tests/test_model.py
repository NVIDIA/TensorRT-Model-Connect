# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from unittest.mock import Mock

import pytest

from families.biogpt.model import load_weights, required_shapes, validate_config


def test_checkpoint_geometry_and_shape_validation(tmp_path):
    import torch
    from transformers import BioGptConfig, BioGptForCausalLM

    config = BioGptConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=83,
        max_position_embeddings=32,
    )
    state = BioGptForCausalLM(config).state_dict()
    assert tuple(state["biogpt.embed_positions.weight"].shape) == (34, 32)
    assert set(required_shapes(config.to_dict())) == set(state)
    state["biogpt.layers.0.self_attn.q_proj.bias"] = torch.zeros(31)
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="q_proj.bias"):
        load_weights(tmp_path, config.to_dict())


def test_decoder_geometry_rejects_incompatible_heads_and_activation():
    from transformers import BioGptConfig

    config = BioGptConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=3,
        vocab_size=83,
    ).to_dict()
    with pytest.raises(ValueError, match="attention heads"):
        validate_config(config)
    config.update(num_attention_heads=4, hidden_act="relu")
    with pytest.raises(ValueError, match="GELU"):
        validate_config(config)


@pytest.mark.parametrize("capacity", [1, 2, 33])
def test_builder_validates_cache_bounds(tmp_path, monkeypatch, capacity):
    from tensorrt_model_connect import BuildRequest
    from transformers import BioGptConfig
    from families.biogpt import model

    config = BioGptConfig(max_position_embeddings=32).to_dict()
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = Mock(return_value={})
    compile_engine = Mock(return_value=b"decoder")
    monkeypatch.setattr(model, "load_weights", weights)
    monkeypatch.setattr(model, "compile_engine", compile_engine)
    monkeypatch.setattr(model, "tokenizer_spec", lambda _: {})
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "biogpt", "text_generation", "fp32",
        max_sequence_length=capacity,
    )
    writer = Mock()
    if capacity == 2:
        model.build(request, writer)
        assert compile_engine.call_args.args[2] == 2
        assert writer.add_json.call_args.args[1]["max_sequence_length"] == 2
    else:
        with pytest.raises(ValueError, match="cache capacity"):
            model.build(request, writer)
        weights.assert_not_called()


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_half_precision_cached_decoder(precision):
    from families.biogpt.tests.decoder_check import check_cached_decoder

    check_cached_decoder(precision)


def test_unsupported_precision_fails_before_weights(tmp_path):
    from tensorrt_model_connect import BuildRequest
    from families.biogpt import model

    with pytest.raises(ValueError, match="precision"):
        model.build(
            BuildRequest(tmp_path, tmp_path / "out.bundle", "biogpt", "text_generation", "int8"),
            None,
        )
