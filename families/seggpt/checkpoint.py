# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Topology and metadata checks for the fixed SegGPT ViT Large profile."""

import json
from pathlib import Path

CANVAS_HEIGHT, CANVAS_WIDTH = 896, 448
PATCH, WIDTH, HEADS, LAYERS = 16, 1024, 16, 24
GRID_HEIGHT, GRID_WIDTH = CANVAS_HEIGHT // PATCH, CANVAS_WIDTH // PATCH
DECODER_WIDTH, PRETRAIN_GRID = 64, 14
MLP_WIDTH, MERGE_INDEX = 4096, 2
TAPS = (5, 11, 17, 23)
EPSILON = 1e-6

MODEL_FIELDS = {
    "architectures": ["SegGptForImageSegmentation"],
    "model_type": "seggpt",
    "image_size": [CANVAS_HEIGHT, CANVAS_WIDTH],
    "patch_size": PATCH,
    "num_channels": 3,
    "hidden_size": WIDTH,
    "num_attention_heads": HEADS,
    "num_hidden_layers": LAYERS,
    "decoder_hidden_size": DECODER_WIDTH,
    "pretrain_image_size": PRETRAIN_GRID * PATCH,
    "mlp_dim": MLP_WIDTH,
    "merge_index": MERGE_INDEX,
    "intermediate_hidden_state_indices": list(TAPS),
    "layer_norm_eps": EPSILON,
    "hidden_act": "gelu",
    "qkv_bias": True,
    "use_relative_position_embeddings": True,
}

PROCESSOR_FIELDS = {
    "image_processor_type": "SegGptImageProcessor",
    "size": {"height": CANVAS_HEIGHT // 2, "width": CANVAS_WIDTH},
    "resample": 3,
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "rescale_factor": 1 / 255,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint configuration key: {key}")
        result[key] = value
    return result


def _matches(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _matches(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches(left, right) for left, right in zip(actual, expected, strict=True)
        )
    return actual == expected


def load_configuration(directory: Path) -> None:
    for name, expected in (
        ("config.json", MODEL_FIELDS),
        ("preprocessor_config.json", PROCESSOR_FIELDS),
    ):
        actual = json.loads(
            (directory / name).read_text(encoding="utf-8"), object_pairs_hook=_unique_object
        )
        if not isinstance(actual, dict):
            raise ValueError(f"{name} must contain an object")
        for key, value in expected.items():
            if key not in actual or not _matches(actual[key], value):
                raise ValueError(f"{name}: SegGPT ViT Large requires {key}={value!r}")


def weight_shapes() -> dict[str, tuple[int, ...]]:
    shapes = {}

    def affine(name, shape):
        shapes[f"{name}.weight"] = shape
        shapes[f"{name}.bias"] = (shape[0],)

    embedding = "model.embeddings."
    for name in (
        "mask_token",
        "segment_token_input",
        "segment_token_prompt",
        "type_token_instance",
        "type_token_semantic",
    ):
        shapes[embedding + name] = (1, 1, 1, WIDTH)
    shapes[embedding + "position_embeddings"] = (1, PRETRAIN_GRID**2 + 1, WIDTH)
    affine(embedding + "patch_embeddings.projection", (WIDTH, 3, PATCH, PATCH))
    affine("model.encoder.layernorm", (WIDTH,))
    for index in range(LAYERS):
        layer = f"model.encoder.layers.{index}."
        affine(layer + "attention.qkv", (3 * WIDTH, WIDTH))
        affine(layer + "attention.proj", (WIDTH, WIDTH))
        shapes[layer + "attention.rel_pos_h"] = (2 * GRID_HEIGHT - 1, WIDTH // HEADS)
        shapes[layer + "attention.rel_pos_w"] = (2 * GRID_WIDTH - 1, WIDTH // HEADS)
        affine(layer + "layernorm_before", (WIDTH,))
        affine(layer + "layernorm_after", (WIDTH,))
        affine(layer + "mlp.lin1", (MLP_WIDTH, WIDTH))
        affine(layer + "mlp.lin2", (WIDTH, MLP_WIDTH))

    affine("decoder.decoder_embed", (PATCH**2 * DECODER_WIDTH, len(TAPS) * WIDTH))
    affine("decoder.decoder_pred.conv", (DECODER_WIDTH, DECODER_WIDTH, 3, 3))
    affine("decoder.decoder_pred.layernorm", (DECODER_WIDTH,))
    affine("decoder.decoder_pred.head", (3, DECODER_WIDTH, 1, 1))
    return shapes


def load_weights(directory: Path):
    import numpy as np
    from safetensors import safe_open

    shapes = weight_shapes()
    with safe_open(directory / "model.safetensors", framework="numpy") as checkpoint:
        if set(checkpoint.keys()) != shapes.keys():
            raise ValueError("unexpected SegGPT tensor inventory")
        for name, shape in shapes.items():
            entry = checkpoint.get_slice(name)
            if entry.get_dtype() != "F32" or tuple(entry.get_shape()) != shape:
                raise ValueError(f"{name}: expected F32 tensor with shape {shape}")
        weights = {name: checkpoint.get_tensor(name) for name in shapes}
    for name, tensor in weights.items():
        if not np.isfinite(tensor).all():
            raise ValueError(f"{name}: tensor must be finite")
    return weights
