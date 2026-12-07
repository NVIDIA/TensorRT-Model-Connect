# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration and shard ownership of the original IDEFICS BF16 checkpoint."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


def positive_int(data, key):
    value = data.get(key)
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError(f"Invalid IDEFICS dimension: {key}")
    return value


@dataclass(frozen=True)
class CheckpointConfig:
    hidden_size: int
    heads: int
    intermediate_size: int
    layers: int
    cross_interval: int
    sequence_length: int
    base_vocab_size: int
    extra_vocab_size: int
    rms_epsilon: float
    vision_width: int
    vision_heads: int
    vision_layers: int
    vision_intermediate_size: int
    vision_epsilon: float
    image_size: int
    patch_size: int
    perceiver_heads: int
    perceiver_head_dim: int
    perceiver_depth: int
    perceiver_latents: int

    @property
    def head_dim(self):
        return self.hidden_size // self.heads

    @property
    def vision_tokens(self):
        return (self.image_size // self.patch_size) ** 2 + 1

    @property
    def vocab_size(self):
        return self.base_vocab_size + self.extra_vocab_size

    def cross_layer(self, layer):
        if not 0 <= layer < self.layers:
            raise ValueError(f"IDEFICS language layer out of range: {layer}")
        index, remainder = divmod(layer, self.cross_interval)
        return index if remainder == 0 else None

    def capacity(self, requested):
        length = self.sequence_length if requested is None else requested
        if type(length) is not int or not 32 <= length <= self.sequence_length:
            raise ValueError("IDEFICS sequence length is outside the checkpoint profile")
        return length

    def weight_shapes(self):
        shapes = {}

        def parameter(name, *shape):
            shapes[name] = shape

        def linear(name, width, height, *, bias=False):
            parameter(name + ".weight", height, width)
            if bias:
                parameter(name + ".bias", height)

        def norm(name, width, *, bias=False):
            parameter(name + ".weight", width)
            if bias:
                parameter(name + ".bias", width)

        def attention(prefix, query, context, projected, output, *, bias=False):
            linear(prefix + ".q_proj", query, projected, bias=bias)
            linear(prefix + ".k_proj", context, projected, bias=bias)
            linear(prefix + ".v_proj", context, projected, bias=bias)
            linear(prefix + output, projected, query, bias=bias)

        def language_block(prefix, context, *, cross=False):
            width = self.hidden_size
            norm(prefix + ".input_layernorm", width)
            norm(prefix + ".post_attention_layernorm", width)
            attn = prefix + (".cross_attn" if cross else ".self_attn")
            attention(attn, width, context, width, ".o_proj")
            if cross:
                norm(attn + ".q_layer_norm", self.head_dim)
                norm(attn + ".k_layer_norm", self.head_dim)
                parameter(prefix + ".alpha_cross_attn", 1)
                parameter(prefix + ".alpha_dense", 1)
            for name in ("gate_proj", "up_proj"):
                linear(prefix + ".mlp." + name, width, self.intermediate_size)
            linear(prefix + ".mlp.down_proj", self.intermediate_size, width)

        parameter("model.embed_tokens.weight", self.base_vocab_size, self.hidden_size)
        parameter(
            "model.embed_tokens.additional_embedding.weight",
            self.extra_vocab_size,
            self.hidden_size,
        )
        norm("model.norm", self.hidden_size)
        linear("lm_head", self.hidden_size, self.base_vocab_size)
        linear("lm_head.additional_fc", self.hidden_size, self.extra_vocab_size)
        for layer in range(self.layers):
            language_block(f"model.layers.{layer}", self.hidden_size)
            index = self.cross_layer(layer)
            if index is not None:
                language_block(
                    f"model.gated_cross_attn_layers.{index}", self.vision_width, cross=True
                )

        width = self.vision_width
        p = "model.vision_model"
        parameter(
            p + ".embeddings.patch_embedding.weight", width, 3, self.patch_size, self.patch_size
        )
        parameter(p + ".embeddings.class_embedding", width)
        parameter(p + ".embeddings.position_embedding.weight", self.vision_tokens, width)
        norm(p + ".pre_layrnorm", width, bias=True)
        for layer in range(self.vision_layers):
            base = f"{p}.encoder.layers.{layer}"
            norm(base + ".layer_norm1", width, bias=True)
            norm(base + ".layer_norm2", width, bias=True)
            attention(base + ".self_attn", width, width, width, ".out_proj", bias=True)
            linear(base + ".mlp.fc1", width, self.vision_intermediate_size, bias=True)
            linear(base + ".mlp.fc2", self.vision_intermediate_size, width, bias=True)

        p = "model.perceiver_resampler"
        inner = self.perceiver_heads * self.perceiver_head_dim
        parameter(p + ".latents", self.perceiver_latents, width)
        norm(p + ".layer_norm", width, bias=True)
        for layer in range(self.perceiver_depth):
            base = f"{p}.blocks.{layer}"
            attention(base + ".0", width, width, inner, ".output_proj")
            for name in ("context", "latents"):
                norm(base + f".0.{name}_layer_norm", width, bias=True)
            for name in ("q", "k"):
                norm(base + f".0.{name}_layer_norm", self.perceiver_head_dim, bias=True)
            norm(base + ".1.ln", width, bias=True)
            linear(base + ".1.fc", width, 4 * width)
            linear(base + ".1.c_proj", 4 * width, width)
        return shapes

    @classmethod
    def from_dict(cls, data):
        vision = data.get("vision_config")
        perceiver = data.get("perceiver_config")
        if (
            data.get("architectures") != ["IdeficsForVisionText2Text"]
            or data.get("model_type") != "idefics"
            or data.get("dtype", data.get("torch_dtype")) != "bfloat16"
            or data.get("hidden_act") != "silu"
            or data.get("cross_layer_activation_function") != "swiglu"
            or data.get("qk_layer_norms") is not True
            or data.get("use_resampler") is not True
            or data.get("tie_word_embeddings") is not False
            or data.get("alpha_type") != "float"
            or not isinstance(vision, dict)
            or vision.get("hidden_act") != "gelu"
            or not isinstance(perceiver, dict)
            or perceiver.get("qk_layer_norms_perceiver") is not True
        ):
            raise ValueError("Unsupported original IDEFICS BF16 configuration")
        cfg = cls(
            hidden_size=positive_int(data, "hidden_size"),
            heads=positive_int(data, "num_attention_heads"),
            intermediate_size=positive_int(data, "intermediate_size"),
            layers=positive_int(data, "num_hidden_layers"),
            cross_interval=positive_int(data, "cross_layer_interval"),
            sequence_length=positive_int(data, "max_sequence_length"),
            base_vocab_size=positive_int(data, "vocab_size"),
            extra_vocab_size=positive_int(data, "additional_vocab_size"),
            rms_epsilon=_epsilon(data.get("rms_norm_eps"), "rms_norm_eps"),
            vision_width=positive_int(vision, "embed_dim"),
            vision_heads=positive_int(vision, "num_attention_heads"),
            vision_layers=positive_int(vision, "num_hidden_layers"),
            vision_intermediate_size=positive_int(vision, "intermediate_size"),
            vision_epsilon=_epsilon(vision.get("layer_norm_eps", 1e-5), "layer_norm_eps"),
            image_size=positive_int(vision, "image_size"),
            patch_size=positive_int(vision, "patch_size"),
            perceiver_heads=positive_int(perceiver, "resampler_n_heads"),
            perceiver_head_dim=positive_int(perceiver, "resampler_head_dim"),
            perceiver_depth=positive_int(perceiver, "resampler_depth"),
            perceiver_latents=positive_int(perceiver, "resampler_n_latents"),
        )
        if (
            cfg.hidden_size % (2 * cfg.heads)
            or cfg.layers % cfg.cross_interval
            or cfg.vision_width % cfg.vision_heads
            or cfg.image_size % cfg.patch_size
            or cfg.hidden_size > 8192
            or cfg.layers > 80
            or cfg.intermediate_size > 22016
            or cfg.vision_intermediate_size > 5120
            or cfg.vision_layers > 32
            or cfg.perceiver_depth > 6
            or cfg.perceiver_heads * cfg.perceiver_head_dim > 1536
            or cfg.sequence_length > 2048
            or cfg.vision_width > 1280
            or cfg.image_size > 224
            or cfg.perceiver_latents > 64
            or cfg.layers // cfg.cross_interval > 20
            or (cfg.base_vocab_size, cfg.extra_vocab_size) != (32000, 3)
        ):
            raise ValueError("Incompatible IDEFICS attention, vocabulary, or patch geometry")
        return cfg


def _epsilon(value, name):
    if (
        type(value) not in (int, float)
        or not 1.1754943508222875e-38 <= value <= 1
        or not math.isfinite(value)
    ):
        raise ValueError(f"Invalid IDEFICS normalization epsilon: {name}")
    return float(value)


def validate_weight_header(name, expected, shape, dtype):
    if tuple(shape) != expected or dtype != "BF16":
        raise ValueError(
            f"Expected BF16 IDEFICS tensor {name} with shape {expected}, got {dtype} {shape}"
        )


def read_object(path):
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return result


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate IDEFICS JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class CheckpointIndex:
    shards: dict[str, Path]

    @classmethod
    def from_directory(cls, directory):
        root = Path(directory)
        weight_map = read_object(root / "model.safetensors.index.json").get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("Missing IDEFICS safetensors weight map")
        paths = {}
        for key, name in weight_map.items():
            if (
                not key
                or not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                raise ValueError(f"Invalid IDEFICS shard for {key!r}")
            paths[key] = root / name
        for shard in set(paths.values()):
            if not shard.is_file():
                raise ValueError(f"Missing IDEFICS shard: {shard.name}")
        return cls(paths)
