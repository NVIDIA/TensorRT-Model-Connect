# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
