# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict import of the publisher's separate text/video attention weights."""

import json
from pathlib import Path


TEXT_PROJECTIONS = {
    "to_q": "add_q_proj",
    "to_k": "add_k_proj",
    "to_v": "add_v_proj",
    "to_out.0": "to_add_out",
    "norm_q": "norm_added_q",
    "norm_k": "norm_added_k",
}


def mapped_key(key):
    if ".attn2." not in key:
        return key
    prefix, projection = key.split(".attn2.")
    for source, target in TEXT_PROJECTIONS.items():
        if projection.startswith(source + "."):
            return prefix + ".attn1." + target + projection[len(source) :]
    raise ValueError("easyanimate checkpoint has an unknown text-attention projection: " + key)


def convert_state_dict(state):
    converted = {}
    for key, value in state.items():
        target = mapped_key(key)
        if target in converted:
            raise ValueError("easyanimate checkpoint repeats a target parameter: " + target)
        converted[target] = value
    return converted


def load_transformer(directory, dtype=None):
    import torch

    dtype = dtype or torch.float32
    from accelerate import init_empty_weights
    from diffusers import EasyAnimateTransformer3DModel
    from safetensors.torch import load_file

    directory = Path(directory)
    with init_empty_weights():
        model = EasyAnimateTransformer3DModel.from_config(
            json.loads((directory / "config.json").read_text())
        )
    state = convert_state_dict(load_file(directory / "diffusion_pytorch_model.safetensors"))
    expected = model.state_dict()
    if expected.keys() != state.keys():
        raise ValueError(
            "easyanimate checkpoint parameter inventory does not match its configuration"
        )
    if any(expected[key].shape != value.shape for key, value in state.items()):
        raise ValueError("easyanimate checkpoint parameter shape does not match its configuration")
    model.load_state_dict(
        {key: value.to(dtype) for key, value in state.items()}, strict=True, assign=True
    )
    return model.eval()
