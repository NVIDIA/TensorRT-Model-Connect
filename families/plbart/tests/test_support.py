# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free support and configuration policy tests for PLBART."""

import pytest

from families.plbart.config import Config
from families.plbart.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, Variant


def test_only_plbart_conditional_generation_resolves():
    metadata = {
        "model_type": "plbart",
        "architectures": ["PLBartForConditionalGeneration"],
    }
    support = describe(ModelMetadata(metadata, {}))
    assert support is not None
    assert support.default_task == "conditional_text_generation"
    assert support.tasks == ("conditional_text_generation",)
    assert support.default_precision == "fp16"
    assert support.variants == (Variant("fp16"), Variant("fp32"))

    for rejected in (
        {"model_type": "bart", "architectures": ["BartForConditionalGeneration"]},
        {"model_type": "plbart", "architectures": ["PLBartModel"]},
        {"model_type": "plbart", "architectures": ["PLBartForCausalLM"]},
        {"model_type": "plbart", "architectures": ["PLBartForSequenceClassification"]},
        {"model_type": "plbart", "architectures": []},
    ):
        assert describe(ModelMetadata(rejected, {})) is None


def test_config_defaults_match_plbart_base():
    cfg = Config.parse(
        {"model_type": "plbart", "architectures": ["PLBartForConditionalGeneration"]},
        None,
        None,
    )
    assert cfg.d_model == 768
    assert cfg.encoder_layers == 6
    assert cfg.decoder_layers == 6
    assert cfg.encoder_heads == 12
    assert cfg.decoder_heads == 12
    assert cfg.encoder_ffn == 3072
    assert cfg.decoder_ffn == 3072
    assert cfg.vocab_size == 50005
    assert cfg.max_position_embeddings == 1024
    assert cfg.scale_embedding is True
    assert cfg.tie_word_embeddings is True
    assert cfg.decoder_start_token_id == 0
    assert cfg.forced_eos_token_id == 2
    assert cfg.capacity == 1024
    assert cfg.default_new_tokens == 20


def test_config_rejects_boolean_as_integer():
    with pytest.raises(ValueError, match="d_model"):
        Config.parse(
            {
                "model_type": "plbart",
                "architectures": ["PLBartForConditionalGeneration"],
                "d_model": True,
            },
            None,
            None,
        )
