# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from unittest.mock import Mock

import pytest

from tensorrt_model_connect import BuildRequest
from families.led import model
from families.led.model import build, load_weights, validate_config


def test_even_local_windows_and_separate_position_limits():
    from transformers import LEDConfig

    config = LEDConfig().to_dict()
    assert validate_config(config) == [512] * config["encoder_layers"]
    with pytest.raises(ValueError, match="positive even"):
        validate_config({**config, "attention_window": 7})
    with pytest.raises(ValueError, match="model_type"):
        validate_config({**config, "model_type": "bart"})
    assert config["max_encoder_position_embeddings"] > config["max_decoder_position_embeddings"]


def test_build_uses_separate_source_and_decode_capacity(tmp_path, monkeypatch):
    from transformers import AutoTokenizer, LEDConfig

    config = LEDConfig(
        attention_window=8, max_encoder_position_embeddings=64,
        max_decoder_position_embeddings=16,
    )
    (tmp_path / "config.json").write_text(config.to_json_string())
    tokenizer = Mock()
    tokenizer.backend_tokenizer.to_str.return_value = "{}"
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(model, "load_weights", lambda *args: {})
    monkeypatch.setattr(model, "compile_engine", lambda *args, **kwargs: b"plan")
    writer = Mock()
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "led", "conditional_text_generation", "fp32",
                           max_sequence_length=64)
    build(request, writer)
    name, runtime = writer.add_json.call_args.args
    assert name == "runtime.json"
    assert (runtime["max_source_length"], runtime["max_decode_length"]) == (64, 16)
    with pytest.raises(ValueError, match="source capacity"):
        build(replace(request, max_sequence_length=72), writer)


@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_build_compiles_both_engines_at_the_requested_precision(tmp_path, monkeypatch, precision):
    from transformers import AutoTokenizer, LEDConfig

    (tmp_path / "config.json").write_text(LEDConfig(attention_window=8, max_encoder_position_embeddings=64,
                                                    max_decoder_position_embeddings=16).to_json_string())
    tokenizer = Mock()
    tokenizer.backend_tokenizer.to_str.return_value = "{}"
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(model, "load_weights", lambda *args: {})
    calls = []
    monkeypatch.setattr(model, "compile_engine", lambda *args, **kwargs: calls.append(kwargs) or b"plan")
    build(BuildRequest(tmp_path, tmp_path / "out.bundle", "led", "conditional_text_generation", precision,
                       max_sequence_length=64), Mock())
    assert [(call["decoder"], call["precision"]) for call in calls] == [(False, precision), (True, precision)]


def test_checkpoint_requires_global_projections(tmp_path):
    import torch
    from transformers import LEDConfig, LEDForConditionalGeneration

    config = LEDConfig(d_model=16, encoder_attention_heads=2, decoder_attention_heads=2,
        encoder_layers=1, decoder_layers=1, encoder_ffn_dim=24, decoder_ffn_dim=24,
        max_encoder_position_embeddings=16, max_decoder_position_embeddings=16, attention_window=8, vocab_size=64)
    state = LEDForConditionalGeneration(config).state_dict()
    del state["led.encoder.layers.0.self_attn.longformer_self_attn.query_global.weight"]
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="query_global.weight"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "led", "conditional_text_generation", "fp32")
    for update in ({"precision": "bf16"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
