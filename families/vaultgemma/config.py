# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VaultGemma decoder topology and native weight layout."""

import json
from dataclasses import dataclass
from pathlib import Path


PREFILL_CHUNK = 64


@dataclass(frozen=True)
class Config:
    width: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    vocab: int
    capacity: int
    bos: int
    eos: int
    epsilon: float
    theta: float
    query_scalar: float

    @property
    def query_width(self):
        return self.heads * self.head_dim

    @property
    def kv_width(self):
        return self.kv_heads * self.head_dim


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate configuration key: {name}")
        result[name] = value
    return result


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _integer(value, field, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{field} must be an integer in [{lo}, {hi}]")
    return value


def _positive(value, field, lo, hi):
    if type(value) not in (int, float) or not (lo <= value <= hi):
        raise ValueError(f"{field} must be finite and in [{lo}, {hi}]")
    return float(value)


def read_config(raw: dict, requested_capacity: int | None) -> Config:
    if raw.get("model_type") != "vaultgemma" or raw.get("architectures") != [
        "VaultGemmaForCausalLM"
    ]:
        raise ValueError("Expected a VaultGemmaForCausalLM checkpoint")
    for name, expected in (
        ("hidden_activation", "gelu_pytorch_tanh"),
        ("attention_bias", False),
        ("mlp_bias", False),
        ("tie_word_embeddings", True),
    ):
        value = raw.get(name, expected)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"VaultGemma requires {name}={expected!r}")
    for name in ("attn_logit_softcapping", "final_logit_softcapping"):
        if name not in raw or raw[name] is not None:
            raise ValueError(f"VaultGemma requires explicit null for {name}")
    if raw.get("quantization_config") is not None:
        raise ValueError("VaultGemma requires an unquantized checkpoint")

    width = _integer(raw.get("hidden_size"), "hidden_size", 1, 32768)
    intermediate = _integer(raw.get("intermediate_size"), "intermediate_size", 1, 131072)
    heads = _integer(raw.get("num_attention_heads"), "num_attention_heads", 1, 256)
    kv_heads = _integer(raw.get("num_key_value_heads"), "num_key_value_heads", 1, heads)
    dim = _integer(raw.get("head_dim"), "head_dim", 2, 256)
    if heads % kv_heads or dim % 2:
        raise ValueError("VaultGemma requires whole GQA groups and an even head_dim")
    layers = _integer(raw.get("num_hidden_layers"), "num_hidden_layers", 1, 128)
    if raw.get("layer_types") != ["full_attention"] * layers:
        raise ValueError("VaultGemma requires full causal attention in every layer")
    vocab = _integer(raw.get("vocab_size"), "vocab_size", 1, 262144)
    maximum = _integer(raw.get("max_position_embeddings"), "max_position_embeddings", 2, 1024)
    capacity = (
        maximum
        if requested_capacity is None
        else _integer(requested_capacity, "max_sequence_length", 2, maximum)
    )
    bos = _integer(raw.get("bos_token_id"), "bos_token_id", 0, vocab - 1)
    eos = _integer(raw.get("eos_token_id"), "eos_token_id", 0, vocab - 1)
    if bos == eos:
        raise ValueError("VaultGemma requires distinct BOS and EOS IDs")
    eps = _positive(raw.get("rms_norm_eps"), "rms_norm_eps", 2.0**-126, 1)
    theta = raw.get("rope_theta", 10000.0)
    for name in ("rope_parameters", "rope_scaling"):
        value = raw.get(name)
        if value is not None:
            if (
                not isinstance(value, dict)
                or value.get("rope_type") != "default"
                or value.keys() - {"rope_type", "rope_theta"}
            ):
                raise ValueError("VaultGemma requires default RoPE")
            theta = value.get("rope_theta", theta)
    theta = _positive(theta, "rope_theta", 1, 2.0**32)
    query_scalar = _positive(raw.get("query_pre_attn_scalar"), "query_pre_attn_scalar", 1, 2.0**32)
    return Config(
        width,
        intermediate,
        heads,
        kv_heads,
        dim,
        layers,
        vocab,
        capacity,
        bos,
        eos,
        eps,
        theta,
        query_scalar,
    )


def tensor_shapes(cfg: Config) -> dict[str, tuple[int, ...]]:
    shapes = {
        "model.embed_tokens.weight": (cfg.vocab, cfg.width),
        "model.norm.weight": (cfg.width,),
    }
    layer_shapes = {
        "input_layernorm.weight": (cfg.width,),
        "pre_feedforward_layernorm.weight": (cfg.width,),
        "self_attn.q_proj.weight": (cfg.query_width, cfg.width),
        "self_attn.k_proj.weight": (cfg.kv_width, cfg.width),
        "self_attn.v_proj.weight": (cfg.kv_width, cfg.width),
        "self_attn.o_proj.weight": (cfg.width, cfg.query_width),
        "mlp.gate_proj.weight": (cfg.intermediate, cfg.width),
        "mlp.up_proj.weight": (cfg.intermediate, cfg.width),
        "mlp.down_proj.weight": (cfg.width, cfg.intermediate),
    }
    for layer in range(cfg.layers):
        shapes.update({f"model.layers.{layer}.{key}": shape for key, shape in layer_shapes.items()})
    return shapes
