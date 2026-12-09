# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .config import CHANNELS, DESCRIPTOR_SIZE, HEADS, LAYERS


def checkpoint_shapes():
    shapes = {}

    def parameter(name, dims, *, bias=True):
        shapes[f"{name}.weight"] = dims
        if bias:
            shapes[f"{name}.bias"] = dims[:1]

    detector = "keypoint_detector"
    input_channels = 1
    for index, channels in enumerate(CHANNELS):
        block = f"{detector}.encoder.conv_blocks.{index}"
        parameter(f"{block}.conv_a", (channels, input_channels, 3, 3))
        parameter(f"{block}.conv_b", (channels, channels, 3, 3))
        input_channels = channels
    width = DESCRIPTOR_SIZE
    parameter(f"{detector}.keypoint_decoder.conv_score_a", (width, CHANNELS[-1], 3, 3))
    parameter(f"{detector}.keypoint_decoder.conv_score_b", (65, width, 1, 1))
    parameter(f"{detector}.descriptor_decoder.conv_descriptor_a", (width, CHANNELS[-1], 3, 3))
    parameter(f"{detector}.descriptor_decoder.conv_descriptor_b", (width, width, 1, 1))

    parameter("positional_encoder.projector", (width // HEADS // 2, 2), bias=False)
    for index in range(LAYERS):
        for kind in ("self", "cross"):
            block = f"transformer_layers.{index}.{kind}"
            for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
                parameter(f"{block}_attention.{projection}", (width, width))
            parameter(f"{block}_mlp.fc1", (2 * width, 2 * width))
            parameter(f"{block}_mlp.layer_norm", (2 * width,))
            parameter(f"{block}_mlp.fc2", (width, 2 * width))
        assignment = f"match_assignment_layers.{index}"
        parameter(f"{assignment}.final_projection", (width, width))
        parameter(f"{assignment}.matchability", (1, width))
        if index < LAYERS - 1:
            parameter(f"token_confidence.{index}.token", (1, width))
    return shapes


def read_weights(directory):
    from safetensors import safe_open

    schema = checkpoint_shapes()
    with safe_open(str(directory / "model.safetensors"), framework="np") as handle:
        names = set(handle.keys())
        if names != schema.keys():
            raise ValueError(
                f"Unexpected LightGlue tensors: missing {sorted(schema.keys() - names)}, "
                f"unexpected {sorted(names - schema.keys())}"
            )
        for name, shape in schema.items():
            metadata = handle.get_slice(name)
            if tuple(metadata.get_shape()) != shape or metadata.get_dtype() != "F32":
                raise ValueError(f"Invalid LightGlue tensor metadata: {name}")
        weights = {name: handle.get_tensor(name) for name in schema}
    for name, tensor in weights.items():
        if not np.isfinite(tensor).all():
            raise ValueError(f"Nonfinite LightGlue weights: {name}")
    return weights
