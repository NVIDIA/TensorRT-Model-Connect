# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read tensors from a component file or the encoder's shard index."""

from contextlib import ExitStack
import json
from pathlib import Path

from safetensors import safe_open

from .config import _unique_json_object


class Weights:
    def __init__(self, stack: ExitStack, directory: Path, filename: str):
        index = directory / f"{filename}.index.json"
        if index.is_file():
            with index.open(encoding="utf-8") as handle:
                data = json.load(handle, object_pairs_hook=_unique_json_object)
            if not isinstance(data, dict) or not isinstance(data.get("weight_map"), dict):
                raise ValueError("PRX shard index must contain a weight_map object")
            self._index = data["weight_map"]
            if not self._index or any(not isinstance(name, str) for name in self._index.values()):
                raise ValueError("PRX shard index must name each tensor's shard")
            names = set(self._index.values())
        else:
            self._index = None
            names = {filename}
        self._sources = {}
        for name in sorted(names):
            if (
                not isinstance(name, str)
                or Path(name).name != name
                or not name.endswith(".safetensors")
            ):
                raise ValueError("Invalid PRX checkpoint shard name")
            self._sources[name] = stack.enter_context(safe_open(directory / name, framework="np"))
        if self._index is None:
            self._index = dict.fromkeys(self._sources[filename].keys(), filename)

    def __contains__(self, name):
        return name in self._index

    def __getitem__(self, name):
        source = self._sources[self._index[name]]
        info = source.get_slice(name)
        if info.get_dtype() not in ("BF16", "F32"):
            raise ValueError(f"PRX weight {name} must be BF16 or F32")
        return source.get_tensor(name)

    def validate(self, shapes):
        for name, shape in shapes.items():
            if name not in self._index:
                raise ValueError(f"PRX checkpoint is missing {name}")
            info = self._sources[self._index[name]].get_slice(name)
            if tuple(info.get_shape()) != shape or info.get_dtype() not in ("BF16", "F32"):
                raise ValueError(f"PRX weight {name} must be BF16 or F32 with shape {shape}")


def _linear(shapes, prefix, output, features, bias=False):
    shapes[f"{prefix}.weight"] = (output, features)
    if bias:
        shapes[f"{prefix}.bias"] = (output,)


def text_shapes(config):
    hidden = config["hidden_size"]
    dim = config["head_dim"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    intermediate = config["intermediate_size"]
    shapes = {"embed_tokens.weight": (config["vocab_size"], hidden), "norm.weight": (hidden,)}
    for index in range(config["num_hidden_layers"]):
        stem = f"layers.{index}"
        for name in ("pre_self_attn", "post_self_attn", "pre_feedforward", "post_feedforward"):
            shapes[f"{stem}.{name}_layernorm.weight"] = (hidden,)
        for projection, width in (("q", heads * dim), ("k", kv_heads * dim), ("v", kv_heads * dim)):
            _linear(shapes, f"{stem}.self_attn.{projection}_proj", width, hidden)
        _linear(shapes, f"{stem}.self_attn.o_proj", hidden, heads * dim)
        for projection in ("gate", "up"):
            _linear(shapes, f"{stem}.mlp.{projection}_proj", intermediate, hidden)
        _linear(shapes, f"{stem}.mlp.down_proj", hidden, intermediate)
    return shapes


def transformer_shapes(config):
    hidden = config["hidden_size"]
    dim = hidden // config["num_heads"]
    channels = config["in_channels"] * config["patch_size"] ** 2
    intermediate = int(hidden * config["mlp_ratio"])
    shapes = {}
    for name, out_features, in_features in (
        ("img_in", hidden, channels),
        ("txt_in", hidden, config["context_in_dim"]),
        ("time_in.in_layer", hidden, 256),
        ("time_in.out_layer", hidden, hidden),
        ("final_layer.adaLN_modulation.1", hidden * 2, hidden),
        ("final_layer.linear", channels, hidden),
    ):
        _linear(shapes, name, out_features, in_features, bias=True)
    for index in range(config["depth"]):
        stem = f"blocks.{index}"
        attn = f"{stem}.attention"
        for layer in ("norm_q", "norm_k", "norm_added_k"):
            shapes[f"{attn}.{layer}.weight"] = (dim,)
        _linear(shapes, f"{attn}.img_qkv_proj", 3 * hidden, hidden)
        _linear(shapes, f"{attn}.txt_kv_proj", 2 * hidden, hidden)
        _linear(shapes, f"{attn}.to_out.0", hidden, hidden)
        _linear(shapes, f"{stem}.modulation.lin", hidden * 6, hidden, bias=True)
        _linear(shapes, f"{stem}.gate_proj", intermediate, hidden)
        _linear(shapes, f"{stem}.up_proj", intermediate, hidden)
        _linear(shapes, f"{stem}.down_proj", hidden, intermediate)
    return shapes


def vae_shapes(config):
    shapes = {}

    def affine(stem, channels):
        shapes[f"{stem}.weight"] = (channels,)
        shapes[f"{stem}.bias"] = (channels,)

    def conv(stem, output, features, kernel=3):
        shapes[f"{stem}.weight"] = (output, features, kernel, kernel)
        shapes[f"{stem}.bias"] = (output,)

    def resnet(stem, output, features):
        affine(f"{stem}.norm1", features)
        affine(f"{stem}.norm2", output)
        conv(f"{stem}.conv1", output, features)
        conv(f"{stem}.conv2", output, output)
        if output != features:
            conv(f"{stem}.conv_shortcut", output, features, kernel=1)

    channels = list(reversed(config["block_out_channels"]))
    hidden = channels[0]
    conv("decoder.conv_in", hidden, config["latent_channels"])
    for index in range(2):
        resnet(f"decoder.mid_block.resnets.{index}", hidden, hidden)
    attention = "decoder.mid_block.attentions.0"
    affine(f"{attention}.group_norm", hidden)
    for name in ("to_q", "to_k", "to_v", "to_out.0"):
        _linear(shapes, f"{attention}.{name}", hidden, hidden, bias=True)
    for index, width in enumerate(channels):
        for layer in range(config["layers_per_block"] + 1):
            resnet(f"decoder.up_blocks.{index}.resnets.{layer}", width, hidden)
            hidden = width
        if index < len(channels) - 1:
            conv(f"decoder.up_blocks.{index}.upsamplers.0.conv", hidden, hidden)
    affine("decoder.conv_norm_out", hidden)
    conv("decoder.conv_out", config["out_channels"], hidden)
    return shapes
