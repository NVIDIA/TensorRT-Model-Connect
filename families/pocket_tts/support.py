# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Support for the MLX export of Pocket TTS."""

from tensorrt_model_connect.model_support import family_support

TOKENIZER_ID = "kyutai/pocket-tts-without-voice-cloning"
TOKENIZER_REVISION = "d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3"
VOICE_FILE = "embeddings/alba.safetensors"

_identity = family_support(
    model_types=("pocket_tts",),
    tasks=("text_to_speech",),
    default_task="text_to_speech",
    default_precision="fp32",
)

_FLOW = {
    "dtype": "float32",
    "flow": {"dim": 512, "depth": 6},
    "transformer": {
        "hidden_scale": 4,
        "max_period": 10000,
        "d_model": 1024,
        "num_heads": 16,
        "num_layers": 6,
    },
    "lookup_table": {
        "dim": 1024,
        "n_bins": 4000,
        "tokenizer": "sentencepiece",
        "tokenizer_path": f"hf://{TOKENIZER_ID}/tokenizer.model@{TOKENIZER_REVISION}",
    },
    "weights_path": None,
}
_MIMI = {
    "dtype": "float32",
    "sample_rate": 24000,
    "channels": 1,
    "frame_rate": 12.5,
    "seanet": {
        "dimension": 512,
        "channels": 1,
        "n_filters": 64,
        "n_residual_layers": 1,
        "ratios": [6, 5, 4],
        "kernel_size": 7,
        "residual_kernel_size": 3,
        "last_kernel_size": 3,
        "dilation_base": 2,
        "pad_mode": "constant",
        "compress": 2,
    },
    "transformer": {
        "d_model": 512,
        "input_dimension": 512,
        "output_dimensions": [512],
        "num_heads": 8,
        "num_layers": 2,
        "layer_scale": 0.01,
        "context": 250,
        "dim_feedforward": 2048,
        "max_period": 10000.0,
    },
    "quantizer": {"dimension": 32, "output_dimension": 512},
    "weights_path": None,
}


def _same_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _same_value(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_value(left, right) for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


def validate_config(config):
    if not isinstance(config, dict) or config.get("model_type") != "pocket_tts":
        raise ValueError("Pocket TTS requires the MLX checkpoint configuration")
    for section, expected in (("flow_lm", _FLOW), ("mimi", _MIMI)):
        if not _same_value(config.get(section), expected):
            raise ValueError(f"Pocket TTS has an unsupported {section} configuration")
    # The source paths document the conversion. This family builds only from local weights.
    allowed = {
        "flow_lm",
        "mimi",
        "model_type",
        "weights_path",
        "weights_path_without_voice_cloning",
        "model_path",
    }
    if config.keys() - allowed or config.get("model_path") is not None:
        raise ValueError("Pocket TTS has unsupported model options")


def describe(metadata):
    support = _identity(metadata)
    if support is None:
        return None
    try:
        validate_config(metadata.config)
    except ValueError:
        return None
    if not {"model.safetensors", VOICE_FILE}.issubset(metadata.files):
        return None
    return support
