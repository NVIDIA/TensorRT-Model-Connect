# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build profile and checkpoint metadata for the latent-space PRX model."""

import json
from dataclasses import dataclass

VAE_SCALE = 8
PATCH_SIZE = 2
LATENT_CHANNELS = 16
TEXT_WIDTH = 2304
TEXT_CAPACITY = 256
VOCAB_SIZE = 256000
IMAGE_SIZE = 1024


@dataclass(frozen=True)
class Profile:
    precision: str
    height: int
    width: int
    text_length: int

    @property
    def latent_height(self):
        return self.height // VAE_SCALE

    @property
    def latent_width(self):
        return self.width // VAE_SCALE

    @property
    def rows(self):
        return self.latent_height // PATCH_SIZE

    @property
    def columns(self):
        return self.latent_width // PATCH_SIZE


def validate_profile(precision, image_height, image_width, max_sequence_length):
    height = IMAGE_SIZE if image_height is None else image_height
    width = IMAGE_SIZE if image_width is None else image_width
    if type(height) is not int or type(width) is not int:
        raise ValueError("PRX image dimensions must be integers")
    stride = VAE_SCALE * PATCH_SIZE
    if (
        min(height, width) < stride
        or height % stride
        or width % stride
        or height * width > IMAGE_SIZE**2
    ):
        raise ValueError(
            "PRX requires positive image dimensions divisible by 16 and at most 1048576 pixels"
        )
    length = TEXT_CAPACITY if max_sequence_length is None else max_sequence_length
    if type(length) is not int or not 1 <= length <= TEXT_CAPACITY:
        raise ValueError("PRX requires max_sequence_length in [1, 256]")
    return Profile(precision, height, width, length)


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate PRX configuration key: {key}")
        result[key] = value
    return result


def _same_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_value(left, right) for left, right in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_value(actual[key], value) for key, value in expected.items()
        )
    return actual == expected


def _checked_json(root, path, required):
    with (root / path).open(encoding="utf-8") as handle:
        data = json.load(handle, object_pairs_hook=_unique_json_object)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    for field, expected in required.items():
        if not _same_value(data.get(field), expected):
            raise ValueError(f"{path} has unsupported {field}: expected {expected!r}")
    return data


def load_configs(root):
    _checked_json(
        root,
        "model_index.json",
        {
            "_class_name": "PRXPipeline",
            "transformer": ["diffusers", "PRXTransformer2DModel"],
            "text_encoder": ["prx", "T5GemmaEncoder"],
            "tokenizer": ["transformers", "GemmaTokenizerFast"],
            "vae": ["diffusers", "AutoencoderKL"],
            "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
        },
    )
    transformer = _checked_json(
        root,
        "transformer/config.json",
        {
            "in_channels": LATENT_CHANNELS,
            "patch_size": PATCH_SIZE,
            "context_in_dim": TEXT_WIDTH,
            "hidden_size": 1792,
            "num_heads": 28,
            "depth": 16,
            "axes_dim": [32, 32],
            "theta": 10000,
            "time_factor": 1000.0,
            "time_max_period": 10000,
            "mlp_ratio": 3.5,
        },
    )
    if transformer.get("bottleneck_size") is not None or transformer.get(
        "resolution_embeds", False
    ):
        raise ValueError("PRX requires the latent transformer without resolution embeddings")

    text = _checked_json(
        root,
        "text_encoder/config.json",
        {
            "model_type": "t5_gemma_module",
            "is_decoder": False,
            "hidden_size": TEXT_WIDTH,
            "intermediate_size": 9216,
            "num_hidden_layers": 26,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "sliding_window": 4096,
            "query_pre_attn_scalar": 256,
            "attn_logit_softcapping": 50.0,
            "rms_norm_eps": 1e-6,
            "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": False,
            "pad_token_id": 0,
            "vocab_size": VOCAB_SIZE,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "layer_types": ["sliding_attention", "full_attention"] * 13,
        },
    )
    vae = _checked_json(
        root,
        "vae/config.json",
        {
            "_class_name": "AutoencoderKL",
            "latent_channels": LATENT_CHANNELS,
            "block_out_channels": [128, 256, 512, 512],
            "layers_per_block": 2,
            "norm_num_groups": 32,
            "out_channels": 3,
            "up_block_types": ["UpDecoderBlock2D"] * 4,
            "mid_block_add_attention": True,
            "act_fn": "silu",
            "use_post_quant_conv": False,
            "scaling_factor": 0.3611,
            "shift_factor": 0.1159,
        },
    )
    _checked_json(
        root,
        "scheduler/scheduler_config.json",
        {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "num_train_timesteps": 1000,
            "shift": 3.0,
        },
    )
    return text, transformer, vae
