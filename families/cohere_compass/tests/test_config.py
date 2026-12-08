# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest

from families.cohere_compass.tokenizer_contract import _require_chat_tokens

from families.cohere_compass.config import parse_config


@pytest.fixture
def config():
    return {
        "model_type": "cohere_compass",
        "architectures": ["CohereCompassForConditionalGeneration"],
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "cohere_compass_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "num_hidden_layers": 4,
            "vocab_size": 256,
            "head_dim": 16,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            "rope_parameters": {
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 50000,
                    "mrope_interleaved": True,
                    "mrope_section": [4, 2, 2],
                },
                "full_attention": None,
            },
            "sliding_window": 4096,
            "max_position_embeddings": 500000,
            "hidden_act": "silu",
            "layer_norm_eps": 1e-5,
            "logit_scale": 0.25,
            "attention_bias": False,
            "tie_word_embeddings": True,
            "bos_token_id": 2,
            "eos_token_id": 3,
        },
        "vision_config": {
            "model_type": "cohere_compass_vision",
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 48,
            "out_hidden_size": 64,
            "num_position_embeddings": 16,
            "depth": 4,
            "deepstack_visual_indexes": [0, 1, 2],
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": 3,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        },
        "fusion_config": {"patch_embeddings": True},
        "vision_start_token_id": 4,
        "vision_end_token_id": 5,
        "image_token_id": 6,
        "video_token_id": 7,
    }


def test_supports_interleaving_and_deepstack(config):
    parsed = parse_config(config)
    assert parsed.text.rope_axes == (0, 1, 2, 0, 1, 2, 0, 0)
    assert parsed.text.sliding_layers == (True, True, True, False)
    assert parsed.vision.position_side == 4
    assert parsed.vision.deepstack_layers == (0, 1, 2)
    assert parsed.image_token_id == 6


@pytest.mark.parametrize(
    ("section", "field", "value", "error"),
    [
        ("text_config", "num_key_value_heads", 3, "num_key_value_heads"),
        ("text_config", "vocab_size", True, "vocab_size"),
        ("text_config", "layer_norm_eps", float("inf"), "layer_norm_eps"),
        ("text_config", "layer_types", ["sliding_attention"], "layer_types"),
        ("text_config", "layer_types", ["full_attention"] * 4, "layer_types"),
        ("vision_config", "num_position_embeddings", 15, "num_position_embeddings"),
        ("vision_config", "deepstack_visual_indexes", [0, 0], "deepstack_visual_indexes"),
        ("vision_config", "out_hidden_size", 32, "out_hidden_size"),
        ("vision_config", "patch_size", 65, "patch_size"),
        ("vision_config", "temporal_patch_size", 9, "temporal_patch_size"),
        ("vision_config", "spatial_merge_size", 9, "spatial_merge_size"),
        ("vision_config", "num_position_embeddings", 513**2, "num_position_embeddings"),
        ("text_config", "sliding_window", 524289, "sliding_window"),
    ],
)
def test_rejects_incompatible_config(config, section, field, value, error):
    config[section][field] = value
    with pytest.raises(ValueError, match=error):
        parse_config(config)


def test_rejects_rope_in_full_attention(config):
    rope = config["text_config"]["rope_parameters"]
    rope["full_attention"] = copy.deepcopy(rope["sliding_attention"])
    with pytest.raises(ValueError, match="full_attention"):
        parse_config(config)


def test_rejects_consistent_text_width_above_the_runtime_limit(config):
    # 513 heads × 16 features = 8208, and three K/V heads divide 513.
    config["text_config"].update(hidden_size=8208, num_attention_heads=513, num_key_value_heads=3)
    config["vision_config"]["out_hidden_size"] = 8208
    with pytest.raises(ValueError, match=r"hidden_size must be an integer in \[1, 8192\]"):
        parse_config(config)


def test_rejects_out_of_range_rotary_base(config):
    config["text_config"]["rope_parameters"]["sliding_attention"]["rope_theta"] = 0.5
    with pytest.raises(ValueError, match="rope_theta"):
        parse_config(config)


def test_nested_boolean_does_not_accept_integer(config):
    config["fusion_config"]["patch_embeddings"] = 1
    with pytest.raises(ValueError, match="fusion_config"):
        parse_config(config)


def test_chat_template_requires_exact_media_and_terminator_ids(config):
    cfg = parse_config(config)
    tokens = {
        "<|START_OF_TURN_TOKEN|>": [9, False],
        "<|USER_TOKEN|>": [10, False],
        "<|CHATBOT_TOKEN|>": [11, False],
        "<|END_OF_TURN_TOKEN|>": [3, True],
        "<|VISION_START|>": [4, True],
        "<|VISION_END|>": [5, True],
        "<|IMAGE_PAD|>": [6, True],
    }
    _require_chat_tokens(tokens, cfg)
    tokens["<|IMAGE_PAD|>"] = [8, True]
    with pytest.raises(ValueError, match="IMAGE_PAD"):
        _require_chat_tokens(tokens, cfg)


@pytest.fixture
def processor():
    return {
        "patch_size": 16,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "do_convert_rgb": True,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "resample": 3,
        "rescale_factor": 1 / 255,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    }


def test_image_processor_resizes_within_the_engine_profile(config, processor):
    from families.cohere_compass.model import _image_profile

    lower, upper, patches = _image_profile(processor, parse_config(config).vision)
    assert lower == 65536
    assert upper == patches * 16**2 == 1048576


def test_build_rejects_capacity_below_the_shortest_image_request(config, processor, tmp_path):
    import json

    from families.cohere_compass.model import build
    from tensorrt_model_connect import BuildRequest

    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "test.bundle",
        family="cohere_compass",
        task="images_text_to_text",
        precision="bf16",
        max_sequence_length=72,
    )
    with pytest.raises(ValueError, match=r"max_sequence_length must be in \[73, 2048\]"):
        build(request, None)
