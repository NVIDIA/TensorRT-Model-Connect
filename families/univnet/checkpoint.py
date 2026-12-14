# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint topology and TensorRT weight layout for the UnivNet c32 generator."""

import json

MEL_BINS = 100
NOISE_CHANNELS = 64
HIDDEN_CHANNELS = 32
SAMPLE_RATE = 24000
STRIDES = (8, 8, 4)
DILATIONS = (1, 3, 9, 27)
SAMPLES_PER_FRAME = 256
SLOPE = 0.2

_CONFIG = {
    "architectures": ["UnivNetModel"],
    "model_type": "univnet",
    "num_mel_bins": MEL_BINS,
    "model_in_channels": NOISE_CHANNELS,
    "model_hidden_channels": HIDDEN_CHANNELS,
    "kernel_predictor_conv_size": 3,
    "kernel_predictor_hidden_channels": 64,
    "kernel_predictor_num_blocks": 3,
    "kernel_predictor_dropout": 0.0,
    "resblock_kernel_sizes": [3, 3, 3],
    "resblock_stride_sizes": list(STRIDES),
    "resblock_dilation_sizes": [list(DILATIONS) for _ in STRIDES],
    "leaky_relu_slope": SLOPE,
}


def validate_frames(frames: int) -> int:
    if type(frames) is not int or not 4 <= frames <= 1024:
        raise ValueError("UnivNet profile must contain 4 to 1024 mel frames")
    return frames


def _object(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError(f"Duplicate UnivNet config key: {key}")
        values[key] = value
    return values


def _same_value(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _same_value(a, e) for a, e in zip(actual, expected, strict=True)
        )
    return actual == expected


def validate_config(path):
    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(config, dict):
        raise ValueError("Expected a UnivNet config object")
    if "model_type" not in config and "architectures" not in config:
        raise ValueError("UnivNet config requires checkpoint identity")
    for key, value in _CONFIG.items():
        if not _same_value(config.get(key, value), value):
            raise ValueError(f"Unsupported UnivNet config field: {key}")
    for key in ("torch_dtype", "dtype"):
        if key in config and config[key] != "float32":
            raise ValueError(f"UnivNet checkpoint {key} must be float32")


def _weight_shapes():
    def conv(name, out_channels, in_channels, kernel, *, transpose=False):
        axes = (in_channels, out_channels) if transpose else (out_channels, in_channels)
        return {f"{name}.weight": (*axes, kernel), f"{name}.bias": (out_channels,)}

    hidden = HIDDEN_CHANNELS
    predictor = NOISE_CHANNELS
    shapes = conv("conv_pre", hidden, NOISE_CHANNELS, 7)
    for stage, stride in enumerate(STRIDES):
        block = f"resblocks.{stage}"
        kernel = f"{block}.kernel_predictor"
        shapes.update(conv(f"{block}.convt_pre", hidden, hidden, 2 * stride, transpose=True))
        shapes.update(conv(f"{kernel}.input_conv", predictor, MEL_BINS, 5))
        for layer in range(3):
            for part in ("conv1", "conv2"):
                shapes.update(conv(f"{kernel}.resblocks.{layer}.{part}", predictor, predictor, 3))
        gates = len(DILATIONS) * 2 * hidden
        shapes.update(conv(f"{kernel}.kernel_conv", gates * hidden * 3, predictor, 3))
        shapes.update(conv(f"{kernel}.bias_conv", gates, predictor, 3))
        for layer in range(len(DILATIONS)):
            shapes.update(conv(f"{block}.resblocks.{layer}.conv", hidden, hidden, 3))
    shapes.update(conv("conv_post", 1, hidden, 7))
    return shapes


def load_weights(directory):
    import torch

    validate_config(directory / "config.json")
    state = torch.load(directory / "pytorch_model.bin", map_location="cpu", weights_only=True)
    shapes = _weight_shapes()
    if not isinstance(state, dict):
        raise ValueError("Expected a UnivNet state dictionary")
    if state.keys() != shapes.keys():
        missing = sorted(shapes.keys() - state.keys())
        unexpected = sorted(map(repr, state.keys() - shapes.keys()))
        raise ValueError(f"UnivNet weights differ from c32 topology: {missing=}, {unexpected=}")
    for name, shape in shapes.items():
        value = state[name]
        if (
            not isinstance(value, torch.Tensor)
            or value.dtype != torch.float32
            or value.layout != torch.strided
            or value.shape != shape
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"Invalid UnivNet weight: {name}")
    return {name: value.detach().contiguous().numpy() for name, value in state.items()}
