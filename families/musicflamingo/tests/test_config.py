# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.musicflamingo.audio_rope import rotary_time_tables
from families.musicflamingo.config import expected_tensors, parse_config, validate_preprocessor


def config_json():
    return {
        "model_type": "musicflamingo",
        "architectures": ["MusicFlamingoForConditionalGeneration"],
        "head_dim": 1280,
        "max_position_embeddings": 1200,
        "audio_token_id": 151667,
        "audio_bos_token_id": 151670,
        "audio_eos_token_id": 151671,
        "audio_frame_step": 0.01,
        "projector_bias": True,
        "projector_hidden_act": "gelu",
        "rope_parameters": {"rope_theta": 1200, "rope_type": "default", "partial_rotary_factor": 0.2},
        "audio_config": {
            "model_type": "audioflamingo3_encoder",
            "hidden_size": 1280,
            "intermediate_size": 5120,
            "num_attention_heads": 20,
            "num_hidden_layers": 32,
            "num_mel_bins": 128,
            "max_source_positions": 1500,
        },
        "text_config": {
            "model_type": "qwen2",
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "num_hidden_layers": 28,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 1_000_000, "rope_type": "default"},
            "vocab_size": 151672,
        },
    }


def test_checkpoint_geometry():
    config = parse_config(config_json())
    assert config.audio_tokens_per_chunk == 750
    assert config.text.max_position_embeddings == 32768
    assert config.audio_rotary_width == 512
    shapes = expected_tensors(config)
    assert sum(np.prod(shape) for shape in shapes.values()) == 8_267_215_360
    assert shapes["multi_modal_projector.linear_1.weight"] == (3584, 1280)
    assert shapes["multi_modal_projector.linear_2.weight"] == (3584, 3584)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("audio_frame_step",), 0.02),
        (("rope_parameters", "partial_rotary_factor"), 0.5),
        (("rope_parameters", "rope_theta"), True),
        (("text_config", "num_key_value_heads"), 4.0),
        (("audio_config", "num_mel_bins"), 80),
    ],
)
def test_rejects_unsupported_geometry(path, value):
    data = config_json()
    target = data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError):
        parse_config(data)


def test_rotary_time_tables_use_two_axes_and_float32():
    config = parse_config(config_json())
    cosine, sine = rotary_time_tables(config)
    assert cosine.shape == sine.shape == (40, 750, 512)
    assert cosine.dtype == sine.dtype == np.float32
    np.testing.assert_array_equal(cosine[0, 0], 1)
    np.testing.assert_array_equal(sine[0, 0], 0)
    timestamp = 39 * 30 + 749 * 0.04
    window_angle = -2 * np.pi * timestamp * 39 / 1200
    frame_angle = -2 * np.pi * timestamp * (749 / 1200 * 2 * np.pi)
    np.testing.assert_allclose(
        sine[39, 749, [0, 1, 256, 257]],
        np.sin([window_angle, window_angle, frame_angle, frame_angle]),
        atol=3e-3,
    )
    # A BF16 angle at this timestamp loses radians before the transcendental.
    angle_bits = np.array([frame_angle], np.float32).view(np.uint32)
    rounded_bf16 = ((angle_bits + 0x7FFF + ((angle_bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)
    assert abs(np.sin(rounded_bf16)[0] - sine[39, 749, 256]) > 0.1


def test_preprocessor_rejects_wrong_markers_and_hop():
    feature = {
        "feature_extractor_type": "WhisperFeatureExtractor",
        "feature_size": 128,
        "sampling_rate": 16000,
        "hop_length": 160,
        "n_fft": 400,
        "chunk_length": 30,
        "n_samples": 480000,
        "nb_max_frames": 3000,
    }
    processor = {
        "processor_class": "MusicFlamingoProcessor",
        "max_audio_len": 1200,
        "audio_token": "<sound>",
        "audio_bos_token": "<|sound_bos|>",
        "audio_eos_token": "<|sound_eos|>",
        "feature_extractor": feature,
    }
    config = parse_config(config_json())
    validate_preprocessor(processor, config)
    with pytest.raises(ValueError, match="audio_token"):
        validate_preprocessor({**processor, "audio_token": "<audio>"}, config)
    feature["hop_length"] = 160.0
    with pytest.raises(ValueError, match="hop_length"):
        validate_preprocessor(processor, config)


def test_reference_defaults_for_rotary_projector_and_audio_tokens():
    data = config_json()
    expected = parse_config(data)
    for key in (
        "rope_parameters", "audio_token_id", "audio_bos_token_id", "audio_eos_token_id",
        "projector_bias", "projector_hidden_act",
    ):
        data.pop(key)
    assert parse_config(data) == expected
    data["rope_parameters"] = None
    with pytest.raises(ValueError, match="rotary"):
        parse_config(data)


def test_audio_token_zero_is_in_vocabulary():
    data = {**config_json(), "audio_token_id": 0}
    assert parse_config(data).audio_token_id == 0
    data["audio_bos_token_id"] = 0
    with pytest.raises(ValueError, match="distinct"):
        parse_config(data)
