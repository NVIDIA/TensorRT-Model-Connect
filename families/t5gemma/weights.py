# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the family-owned T5Gemma safetensors layout."""

from contextlib import ExitStack, contextmanager
from pathlib import Path

from safetensors import safe_open

from .config import parse_json_object


def _attention(layout, prefix, module, key_hidden):
    width = module.heads * module.head_dim
    layout[f"{prefix}.q_proj.weight"] = (width, module.hidden)
    layout[f"{prefix}.k_proj.weight"] = (module.kv_width, key_hidden)
    layout[f"{prefix}.v_proj.weight"] = (module.kv_width, key_hidden)
    layout[f"{prefix}.o_proj.weight"] = (module.hidden, width)


def _layer(layout, prefix, module, encoder_hidden):
    _attention(layout, f"{prefix}.self_attn", module, module.hidden)
    norms = ["self_attn", "feedforward"]
    if encoder_hidden is not None:
        _attention(layout, f"{prefix}.cross_attn", module, encoder_hidden)
        norms.append("cross_attn")
    for norm in norms:
        for stage in ("pre", "post"):
            layout[f"{prefix}.{stage}_{norm}_layernorm.weight"] = (module.hidden,)
    for name in ("gate", "up"):
        layout[f"{prefix}.mlp.{name}_proj.weight"] = (module.ffn, module.hidden)
    layout[f"{prefix}.mlp.down_proj.weight"] = (module.hidden, module.ffn)


def weight_layout(config):
    layout = {}
    for side, module, encoder_hidden in (
        ("encoder", config.encoder, None),
        ("decoder", config.decoder, config.encoder.hidden),
    ):
        root = f"model.{side}"
        layout[f"{root}.embed_tokens.weight"] = (module.vocab, module.hidden)
        layout[f"{root}.norm.weight"] = (module.hidden,)
        for layer in range(len(module.layers)):
            _layer(layout, f"{root}.layers.{layer}", module, encoder_hidden)
    return layout


def _shard_names(directory, layout):
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        return dict.fromkeys(layout, "model.safetensors")
    names = parse_json_object(index.read_bytes()).get("weight_map")
    if not isinstance(names, dict) or layout.keys() - names.keys():
        raise ValueError("T5Gemma checkpoint index is missing required weights")
    return {key: _validate_shard_name(names[key]) for key in layout}


def _validate_shard_name(name):
    if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
        raise ValueError("T5Gemma checkpoint index contains an invalid shard filename")
    return name


@contextmanager
def open_weights(directory, config, *, framework):
    layout = weight_layout(config)
    names = _shard_names(directory, layout)
    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(safe_open(directory / name, framework=framework))
            for name in sorted(set(names.values()))
        }
        tensors = {key: shards[name] for key, name in names.items()}
        for key, shape in layout.items():
            tensor = tensors[key].get_slice(key)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() not in ("BF16", "F32"):
                raise ValueError(f"T5Gemma weight {key} must be BF16 or F32 with shape {shape}")
        yield tensors
