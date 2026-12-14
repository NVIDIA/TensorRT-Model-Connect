# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the omitted Qwen2 defaults and the audio encoder's length contract."""

import math

import pytest

from families.qwen2_audio.config import expected_tensors, parse_config, valid_audio_frames


def checkpoint_config():
    return {
        "architectures": ["Qwen2AudioForConditionalGeneration"],
        "model_type": "qwen2_audio",
        "audio_config": {
            "model_type": "qwen2_audio_encoder",
            "num_mel_bins": 128,
            "encoder_layers": 32,
            "encoder_attention_heads": 20,
            "encoder_ffn_dim": 5120,
            "d_model": 1280,
            "max_source_positions": 1500,
        },
        "text_config": {
            "model_type": "qwen2",
            "intermediate_size": 11008,
            "max_position_embeddings": 8192,
            "rope_theta": 10000,
            "rms_norm_eps": 1e-5,
            "sliding_window": 32768,
            "vocab_size": 156032,
        },
        "audio_token_index": 151646,
    }


def test_weight_inventory_matches_checkpoint_metadata():
    config = parse_config(checkpoint_config())
    weights = expected_tensors(config)
    assert len(weights) == 876
    assert sum(math.prod(shape) for shape in weights.values()) == 8_397_094_912
    assert weights["language_model.model.layers.31.self_attn.k_proj.bias"] == (4096,)
    assert weights["multi_modal_projector.linear.weight"] == (4096, 1280)


@pytest.mark.parametrize(("samples", "expected"), [(0, (0, 0)), (320, (1, 0)),
                                                    (321, (2, 1)), (480_000, (1500, 750))])
def test_audio_attention_and_pool_lengths(samples, expected):
    assert valid_audio_frames(samples) == expected


@pytest.mark.parametrize("key,value", [("use_sliding_window", True), ("hidden_size", None),
                                       ("num_attention_heads", 31), ("rms_norm_eps", 1e-70)])
def test_unsupported_decoder_geometry_fails(key, value):
    raw = checkpoint_config()
    raw["text_config"][key] = value
    with pytest.raises(ValueError):
        parse_config(raw)


def test_default_rope_rejects_ignored_scaling_and_extra_parameters():
    raw = checkpoint_config()
    text = raw["text_config"]
    text["rope_parameters"] = {"rope_type": "default", "rope_theta": 10000}
    text["rope_scaling"] = {"factor": 3}
    with pytest.raises(ValueError, match="rope_scaling"):
        parse_config(raw)
    del text["rope_scaling"]
    text["rope_parameters"]["factor"] = 3
    with pytest.raises(ValueError, match="rope_parameters"):
        parse_config(raw)


@pytest.mark.parametrize("capacity", [True, 1024.5])
def test_bundle_builder_rejects_non_integer_capacity(tmp_path, capacity):
    import json

    from families.qwen2_audio.model import build
    from tensorrt_model_connect import BuildRequest

    (tmp_path / "config.json").write_text(json.dumps(checkpoint_config()), encoding="utf-8")
    request = BuildRequest(model_dir=tmp_path, output_path=tmp_path / "test.bundle",
                           family="qwen2_audio", task="audio_text_to_text", precision="bf16", max_sequence_length=capacity)
    with pytest.raises(ValueError, match="max_sequence_length must be an integer"):
        build(request, object())


def test_explicit_null_kv_heads_uses_attention_head_count():
    raw = checkpoint_config()
    raw["text_config"]["num_attention_heads"] = 16
    raw["text_config"]["num_key_value_heads"] = None
    assert parse_config(raw).text.num_key_value_heads == 16


def test_fp16_storage_checks_the_rounded_value():
    import numpy as np

    from families.qwen2_audio.checkpoint import engine_array

    values = np.array([-65519.0, 65505.0], dtype=np.float32)
    rounded = engine_array(values, "fp16")
    assert rounded.dtype == np.float16
    assert rounded.tolist() == [-65504.0, 65504.0]
    for value in (-65520.0, 65520.0):
        with pytest.raises(ValueError, match="float16 range"):
            engine_array(np.array([value], dtype=np.float32), "fp16")
