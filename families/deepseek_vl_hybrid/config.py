# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the topology and processor contract used by the native family."""

from .checkpoint import HEAD_DIM, HEADS, HIDDEN, IMAGE_TOKENS, LAYERS, SAM_SIZE, SIGLIP_SIZE, VOCAB


MAX_CAPACITY = 2048
MIN_CAPACITY = 640
DEFAULT_CAPACITY = 1024
IMAGE_TOKEN_ID = 100015
BOS = 100000
EOS = 100001

PROMPT_PREFIX = (
    "You are a helpful language and vision assistant. You are able to understand the visual content "
    "that the user provides, and assist the user with a variety of tasks using natural language.\n\nUser: "
)
PROMPT_SUFFIX = "\n\nAssistant:"
IMAGE_PLACEHOLDER = "<image_placeholder>"


def _matches(actual, expected):
    if type(expected) is dict:
        return (
            type(actual) is dict
            and actual.keys() == expected.keys()
            and all(_matches(actual[key], value) for key, value in expected.items())
        )
    if type(expected) is list:
        return (
            type(actual) is list
            and len(actual) == len(expected)
            and all(_matches(left, right) for left, right in zip(actual, expected, strict=True))
        )
    if type(expected) is float:
        return type(actual) in (float, int) and actual == expected
    return type(actual) is type(expected) and actual == expected


def _check(config, required, optional=None):
    if not isinstance(config, dict):
        raise ValueError("DeepSeek-VL Hybrid requires a configuration object")
    for name, expected in required.items():
        if name not in config or not _matches(config[name], expected):
            raise ValueError(f"DeepSeek-VL Hybrid requires a compatible {name}")
    for name, expected in (optional or {}).items():
        if name in config and not _matches(config[name], expected):
            raise ValueError(f"DeepSeek-VL Hybrid has an incompatible {name}")


def validate_model(config):
    _check(
        config,
        {
            "model_type": "deepseek_vl_hybrid",
            "architectures": ["DeepseekVLHybridForConditionalGeneration"],
            "image_token_id": IMAGE_TOKEN_ID,
        },
        {"tie_word_embeddings": False, "torch_dtype": "float16", "dtype": "float16"},
    )
    _check(
        config.get("text_config"),
        {
            "model_type": "llama",
            "hidden_size": HIDDEN,
            "intermediate_size": 11008,
            "num_hidden_layers": LAYERS,
            "num_attention_heads": HEADS,
            "num_key_value_heads": HEADS,
            "head_dim": HEAD_DIM,
            "vocab_size": VOCAB,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 16384,
        },
        {
            "attention_bias": False,
            "mlp_bias": False,
            "use_cache": True,
            "rope_scaling": None,
            "rope_theta": 10000.0,
            "pretraining_tp": 1,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
            "tie_word_embeddings": False,
        },
    )
    _check(
        config.get("vision_config"),
        {
            "model_type": "siglip_vision_model",
            "image_size": SIGLIP_SIZE,
            "patch_size": 16,
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-6,
            "vision_use_head": False,
        },
        {"num_channels": 3},
    )
    _check(
        config.get("high_res_vision_config"),
        {
            "model_type": "sam_vision_model",
            "image_size": SAM_SIZE,
            "patch_size": 16,
            "hidden_size": 768,
            "output_channels": 256,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "mlp_dim": 3072,
            "window_size": 14,
            "global_attn_indexes": [2, 5, 8, 11],
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-6,
        },
        {"qkv_bias": True, "use_rel_pos": True, "use_abs_pos": True, "num_channels": 3},
    )


def validate_processor(config):
    _check(
        config,
        {
            "size": {"height": SIGLIP_SIZE, "width": SIGLIP_SIZE},
            "high_res_size": {"height": SAM_SIZE, "width": SAM_SIZE},
            "image_processor_type": "DeepseekVLHybridImageProcessor",
            "high_res_resample": 3,
            "resample": 2,
            "min_size": 14,
            "do_normalize": True,
            "do_resize": True,
            "do_rescale": True,
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "high_res_image_mean": [0.48145466, 0.4578275, 0.40821073],
            "high_res_image_std": [0.26862954, 0.26130258, 0.27577711],
            "background_color": [122, 116, 104],
            "rescale_factor": 1 / 255,
        },
        {"do_pad": True, "num_image_tokens": IMAGE_TOKENS},
    )


def max_sequence_length(value):
    if type(value) is not int or not MIN_CAPACITY <= value <= MAX_CAPACITY:
        raise ValueError(
            f"DeepSeek-VL Hybrid sequence capacity must be in [{MIN_CAPACITY}, {MAX_CAPACITY}]"
        )
    return value
