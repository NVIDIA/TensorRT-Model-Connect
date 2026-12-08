# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib

import pytest

from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_resolves_checkpoint_to_bf16_text_continuation():
    metadata = ModelMetadata(
        config={
            "model_type": "recurrent_gemma",
            "architectures": ["RecurrentGemmaForCausalLM"],
        },
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "recurrent_gemma"
    assert support.tasks == ("text_continuation",)
    assert support.default_task == "text_continuation"
    assert support.default_precision == "bf16"


def _parse(config):
    module = importlib.import_module("families.recurrent_gemma.config")
    return module.GemmaConfig.parse({"model_type": "recurrent_gemma", **config})


def test_checkpoint_geometry_uses_reference_defaults():
    config = _parse({"intermediate_size": 15360, "num_key_value_heads": 1})
    assert config.blocks == ("recurrent", "recurrent", "attention") * 8 + ("recurrent",) * 2
    assert config.intermediate == 7680
    assert config.head_dim == 256
    assert config.rotary_width == 128
    assert config.window == 2048


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_attention_heads": 10.0}, "num_attention_heads"),
        ({"num_key_value_heads": 3}, "num_key_value_heads"),
        ({"lru_width": 1600}, "lru_width"),
        ({"head_dim": 512}, "head_dim"),
        ({"tie_word_embeddings": False}, "tie_word_embeddings"),
        ({"partial_rotary_factor": 0.25}, "partial_rotary_factor"),
        ({"rms_norm_eps": 1e-100}, "rms_norm_eps"),
        ({"logits_soft_cap": None}, "logits_soft_cap"),
        ({"_block_types": ["attention"]}, "_block_types"),
    ],
)
def test_rejects_invalid_or_unsupported_checkpoint_options(overrides, message):
    with pytest.raises(ValueError, match=message):
        _parse(overrides)


def test_rejects_corrupt_sentencepiece_before_reading_weights(tmp_path):
    pytest.importorskip("sentencepiece")
    from tensorrt_model_connect.build import BuildRequest

    from families.recurrent_gemma.model import build

    (tmp_path / "config.json").write_text('{"model_type": "recurrent_gemma"}', encoding="utf-8")
    (tmp_path / "tokenizer.model").write_bytes(b"invalid sentencepiece protobuf")
    request = BuildRequest(
        tmp_path, tmp_path / "invalid.bundle", "recurrent_gemma", "text_continuation", "bf16"
    )
    with pytest.raises(ValueError, match="does not contain a SentencePiece model"):
        build(request, None)
