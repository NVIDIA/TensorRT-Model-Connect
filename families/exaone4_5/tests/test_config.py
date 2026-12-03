# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side tests of EXAONE's checkpoint and attention geometry."""

from copy import deepcopy

import pytest

from families.exaone4_5.config import ModelConfig


def checkpoint_config():
    return {
        "model_type": "exaone4_5",
        "architectures": ["Exaone4_5_ForConditionalGeneration"],
        "tie_word_embeddings": False,
        "vocab_size": 153600,
        "image_token_id": 67,
        "vision_start_token_id": 73,
        "vision_end_token_id": 74,
        "video_token_id": 68,
        "text_config": {
            "model_type": "exaone4_5_text",
            "hidden_size": 5120,
            "intermediate_size": 27392,
            "num_attention_heads": 40,
            "num_key_value_heads": 8,
            "num_hidden_layers": 4,
            "vocab_size": 153600,
            "eos_token_id": 53,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 262144,
            "sliding_window": 4096,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_scaling": {
                "rope_type": "llama3",
                "rope_theta": 1000000.0,
                "factor": 16.0,
                "high_freq_factor": 4.0,
                "low_freq_factor": 1.0,
                "original_max_position_embeddings": 8192,
            },
        },
        "vision_config": {
            "model_type": "exaone4_5_vision",
            "hidden_size": 2048,
            "out_hidden_size": 5120,
            "depth": 4,
            "num_heads": 32,
            "num_key_value_heads": 8,
            "intermediate_size": 5120,
            "hidden_act": "silu",
            "fullatt_block_indexes": [3],
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "in_channels": 3,
            "window_size": 112,
        },
    }


def test_config_keeps_text_and_vision_attention_layouts():
    config = ModelConfig.from_dict(checkpoint_config())
    assert config.text.head_dim == 128
    assert config.text.local_attention == (True, True, True, False)
    assert config.vision.head_dim == 64
    assert config.vision.window_merge_cells == 4
    assert config.vision.full_attention == frozenset({3})
    assert config.vision.patch_values == 1176


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("text_config", "num_hidden_layers", True),
        ("text_config", "num_attention_heads", 40.0),
        ("text_config", "num_key_value_heads", 7),
        ("text_config", "layer_types", ["full_attention"] * 3),
        ("text_config", "hidden_act", "gelu"),
        ("text_config", "rms_norm_eps", 1e-50),
        ("text_config", "rms_norm_eps", 1e-40),
        ("vision_config", "temporal_patch_size", 5),
        ("vision_config", "patch_size", 56),
        ("text_config", "rope_scaling", {"rope_type": "default"}),
        ("vision_config", "out_hidden_size", 4096),
        ("vision_config", "num_key_value_heads", 7),
        ("vision_config", "fullatt_block_indexes", [4]),
        ("vision_config", "window_size", 111),
    ],
)
def test_invalid_or_unsupported_config_is_rejected(section, key, value):
    data = deepcopy(checkpoint_config())
    data[section][key] = value
    with pytest.raises(ValueError, match="rope_type" if key == "rope_scaling" else key):
        ModelConfig.from_dict(data)
