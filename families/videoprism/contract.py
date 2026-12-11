# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build contract for the fixed VideoPrism LvT base profile."""

VIDEO_TASK = "text_video_to_relevance"
IMAGE_TASK = "text_image_to_relevance"
FRAMES = 16
IMAGE = 288
PATCH = 18
PATCHES = (IMAGE // PATCH) ** 2
WIDTH = 768
HEADS = 12
INTERMEDIATE = 3072
TOKENS = 64
VOCAB = 32000
SPATIAL_LAYERS = 12
TEMPORAL_LAYERS = 4
AUXILIARY_LAYERS = 2
TEXT_LAYERS = 12
EPSILON = 1e-6
SOFTCAP = 50.0


def _require_fields(config, section, fields):
    if not isinstance(config, dict):
        raise ValueError(f"VideoPrism requires {section} to be a JSON object")
    for name, expected in fields.items():
        value = config.get(name)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"VideoPrism requires {section}.{name}={expected!r}")


def validate_model_config(config):
    _require_fields(
        config,
        "config",
        {
            "architectures": ["VideoPrismClipModel"],
            "model_type": "videoprism",
            "dtype": "float32",
        },
    )
    shared = {
        "apply_l2norm": True,
        "hidden_size": WIDTH,
        "num_attention_heads": HEADS,
        "intermediate_size": INTERMEDIATE,
        "layer_norm_eps": EPSILON,
        "attn_logit_softcapping": SOFTCAP,
        "qkv_bias": True,
    }
    _require_fields(
        config.get("vision_config", {}),
        "vision_config",
        shared
        | {
            "image_size": IMAGE,
            "num_frames": FRAMES,
            "num_channels": 3,
            "tubelet_size": [1, PATCH, PATCH],
            "num_spatial_layers": SPATIAL_LAYERS,
            "num_temporal_layers": TEMPORAL_LAYERS,
            "num_auxiliary_layers": AUXILIARY_LAYERS,
            "hidden_act": "gelu_python",
        },
    )
    _require_fields(
        config.get("text_config", {}),
        "text_config",
        shared
        | {
            "vocab_size": VOCAB,
            "max_position_embeddings": TOKENS,
            "num_hidden_layers": TEXT_LAYERS,
            "pad_token_id": 0,
            "hidden_act": "relu",
        },
    )


def validate_configs(config, processor):
    validate_model_config(config)
    _require_fields(
        processor.get("video_processor", {}),
        "video_processor",
        {
            "do_convert_rgb": True,
            "do_normalize": False,
            "do_rescale": True,
            "do_resize": True,
            "num_frames": FRAMES,
            "resample": 1,
            "rescale_factor": 1 / 255,
            "size": {"height": IMAGE, "width": IMAGE},
        },
    )


def attention_mask():
    """Causally mask future text positions, including the trailing CLS token."""
    import numpy as np

    blocked = np.triu(np.ones((TOKENS + 1, TOKENS + 1), dtype=bool), k=1)
    return np.where(blocked, np.finfo(np.float32).min, 0).astype(np.float32)[None, None]
