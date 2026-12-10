# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supported UDOP-large checkpoint settings."""

import json

_EXPECTED_MODEL = {
    "architectures": ["UdopForConditionalGeneration"],
    "model_type": "udop",
    "d_ff": 4096,
    "d_kv": 64,
    "d_model": 1024,
    "num_decoder_layers": 24,
    "num_heads": 16,
    "num_layers": 24,
    "dense_act_fn": "relu",
    "feed_forward_proj": "relu",
    "is_encoder_decoder": True,
    "is_gated_act": False,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
    "relative_bias_args": [{"type": "1d"}, {"type": "horizontal"}, {"type": "vertical"}],
    "image_size": 224,
    "patch_size": 16,
    "max_2d_position_embeddings": 1024,
    "num_channels": 3,
    "layer_norm_epsilon": 1e-6,
    "vocab_size": 33201,
    "decoder_start_token_id": 0,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "tie_word_embeddings": True,
}

_PREPROCESS = {
    "size": {"height": 224, "width": 224},
    "resample": 2,
    "do_resize": True,
    "do_rescale": True,
    "rescale_factor": 1 / 255,
    "do_normalize": True,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
}


def _equal(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(
            _equal(value[key], item) for key, item in expected.items()
        )
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _equal(actual, item) for actual, item in zip(value, expected, strict=True)
        )
    return value == expected


def check_config(directory):
    model = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    from transformers import LayoutLMv3ImageProcessor, UdopConfig

    defaults = UdopConfig().to_dict()
    defaults["num_decoder_layers"] = model.get("num_layers", defaults["num_layers"])
    for name, expected in _EXPECTED_MODEL.items():
        if not _equal(model.get(name, defaults.get(name)), expected):
            raise ValueError(f"unsupported UDOP model setting {name}: expected {expected!r}")
    preprocessor = json.loads((directory / "preprocessor_config.json").read_text(encoding="utf-8"))
    image_defaults = LayoutLMv3ImageProcessor().to_dict()
    image_defaults["resample"] = int(image_defaults["resample"])
    for name, expected in _PREPROCESS.items():
        if not _equal(preprocessor.get(name, image_defaults.get(name)), expected):
            raise ValueError(f"unsupported UDOP image setting {name}: expected {expected!r}")
