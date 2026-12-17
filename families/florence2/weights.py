# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Translate the original Microsoft base checkpoint to the built-in Transformers module."""

import json
import re

import torch
from safetensors.torch import load_file
from transformers import Florence2Config, Florence2ForConditionalGeneration


def model_key(key):
    if key.startswith("language_model.model."):
        return "model.language_model." + key.removeprefix("language_model.model.")
    if key.startswith("language_model.lm_head."):
        return key.removeprefix("language_model.")
    projector_keys = {
        "image_pos_embed.": "image_position_embed.",
        "visual_temporal_embed.": "visual_temporal_embed.",
        "image_proj_norm.": "image_proj_norm.",
    }
    if key == "image_projection":
        return "model.multi_modal_projector.image_projection.weight"
    for original, current in projector_keys.items():
        if key.startswith(original):
            return "model.multi_modal_projector." + current + key.removeprefix(original)
    if key.startswith("vision_tower.convs."):
        return "model." + key.replace(".proj.", ".conv.")
    if key.startswith("vision_tower.blocks."):
        key = re.sub(r"\.(window_attn|channel_attn)\.norm\.", ".norm1.", key)
        return "model." + (
            key.replace(".ffn.norm.", ".norm2.")
            .replace(".fn.dw.", ".")
            .replace(".fn.net.", ".")
            .replace(".fn.", ".")
        )
    raise ValueError(f"Unrecognized Florence-2 checkpoint tensor {key!r}")


def load_model(directory):
    raw = json.loads((directory / "config.json").read_text())
    vision = dict(raw["vision_config"])
    vision["embed_dim"] = vision.pop("dim_embed")
    vision["max_temporal_embeddings"] = vision.pop("visual_temporal_embedding")[
        "max_temporal_embeddings"
    ]
    vision["max_position_embeddings"] = vision.pop("image_pos_embed")["max_pos_embeddings"]
    vision.pop("model_type")
    config = Florence2Config(
        vision_config=vision,
        text_config={**raw["text_config"], "model_type": "bart"},
        bos_token_id=raw["bos_token_id"],
        eos_token_id=raw["eos_token_id"],
        pad_token_id=raw["pad_token_id"],
        attn_implementation="eager",
    )
    model = Florence2ForConditionalGeneration(config).float().eval()
    weights = load_file(directory / "model.safetensors")
    bias = weights.pop("language_model.final_logits_bias")
    if torch.count_nonzero(bias).item():
        raise ValueError("Florence-2 base requires the original zero output bias")
    converted = {}
    for key, value in weights.items():
        new_key = model_key(key)
        if new_key in converted:
            raise ValueError(f"Duplicate Florence-2 tensor {new_key}")
        converted[new_key] = value.T if key == "image_projection" else value
    tied_key = "model.language_model.shared.weight"
    for name in (
        "lm_head.weight",
        "model.language_model.encoder.embed_tokens.weight",
        "model.language_model.decoder.embed_tokens.weight",
    ):
        if name in converted and not torch.equal(converted[name], converted[tied_key]):
            raise ValueError(f"Florence-2 tied tensor differs from {tied_key}: {name}")
        converted[name] = converted[tied_key]
    model.load_state_dict(converted, strict=True)
    return model
