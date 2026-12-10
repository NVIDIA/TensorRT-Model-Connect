# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the parallel residual, sigmoid-routed Cohere2 MoE topology."""

import json
from dataclasses import dataclass
from pathlib import Path


FULL = "full_attention"
SLIDING = "sliding_attention"
MAX_SEQUENCE_LENGTH = 8192
MAX_PLAN_BYTES = 143 << 30


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"{path.name}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must hold a JSON object")
    return value


def _integer(raw, key, minimum=1, maximum=2**31 - 1):
    value = raw.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")
    return value


def _positive_float(raw, key):
    value = raw.get(key)
    if type(value) not in (int, float) or not 2**-126 <= value <= 3.402823466e38:
        raise ValueError(f"{key} must be a finite positive normal FP32 number")
    return float(value)


@dataclass(frozen=True)
class Cohere2MoeConfig:
    hidden_size: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab_size: int
    layer_types: tuple[str, ...]
    max_position_embeddings: int
    sliding_window: int
    intermediate_size: int
    dense_intermediate_size: int
    dense_layers: int
    experts: int
    top_k: int
    rope_theta: float
    rms_norm_eps: float
    logit_scale: float
    bos_token_id: int
    eos_token_id: int

    @property
    def attention_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    def uses_rope(self, index: int) -> bool:
        return index < self.dense_layers or self.layer_types[index] == SLIDING


def parse_config(raw: dict) -> Cohere2MoeConfig:
    expected = {
        "model_type": "cohere2_moe",
        "architectures": ["Cohere2MoeForCausalLM"],
        "dtype": "bfloat16",
        "num_shared_experts": 0,
        "norm_topk_prob": False,
        "expert_selection_fn": "sigmoid",
        "attention_bias": False,
        "use_gated_activation": True,
        "hidden_act": "silu",
        "use_parallel_block": True,
        "use_parallel_embedding": False,
        "use_qk_norm": False,
        "prefix_dense_sliding_window_pattern": 1,
        "rope_scaling": None,
    }
    defaults = {
        "tie_word_embeddings": True,
        "attention_dropout": 0.0,
    }
    for key, value in (expected | defaults).items():
        actual = raw.get(key, defaults.get(key))
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{key} must be {value!r}")
    for key in ("quantization_config", "rope_parameters", "mlp_layer_types"):
        if key in raw:
            raise ValueError(f"unsupported Cohere2 MoE configuration field {key!r}")

    num_layers = _integer(raw, "num_hidden_layers", maximum=256)
    layer_types = raw.get("layer_types")
    if (
        not isinstance(layer_types, list)
        or len(layer_types) != num_layers
        or any(layer not in (FULL, SLIDING) for layer in layer_types)
    ):
        raise ValueError("layer_types must identify the attention of every layer")
    hidden = _integer(raw, "hidden_size", maximum=65536)
    heads = _integer(raw, "num_attention_heads", maximum=256)
    kv_heads = _integer(raw, "num_key_value_heads", maximum=heads)
    head_dim = _integer(raw, "head_dim", minimum=2, maximum=256)
    if head_dim % 2 or heads % kv_heads:
        raise ValueError("rotary width must be even and query heads must divide into KV groups")
    vocab = _integer(raw, "vocab_size", minimum=256, maximum=1 << 20)
    experts = _integer(raw, "num_experts", maximum=1024)
    theta = _positive_float(raw, "rope_theta")
    if theta < 1:
        raise ValueError("rope_theta must be at least 1")
    max_sequence = _integer(raw, "max_position_embeddings")
    data = Cohere2MoeConfig(
        hidden_size=hidden,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=vocab,
        layer_types=tuple(layer_types),
        max_position_embeddings=max_sequence,
        sliding_window=_integer(raw, "sliding_window", maximum=max_sequence),
        intermediate_size=_integer(raw, "intermediate_size", maximum=65536),
        dense_intermediate_size=_integer(raw, "prefix_dense_intermediate_size", maximum=65536),
        dense_layers=_integer(raw, "first_k_dense_replace", minimum=0, maximum=num_layers),
        experts=experts,
        top_k=_integer(raw, "num_experts_per_tok", maximum=min(experts, 64)),
        rope_theta=theta,
        rms_norm_eps=_positive_float(raw, "rms_norm_eps"),
        logit_scale=_positive_float(raw, "logit_scale"),
        bos_token_id=_integer(raw, "bos_token_id", minimum=0, maximum=vocab - 1),
        eos_token_id=_integer(raw, "eos_token_id", minimum=0, maximum=vocab - 1),
    )
    largest = max(
        vocab,
        data.attention_width,
        data.dense_intermediate_size,
        experts * data.intermediate_size * 2,
    )
    if largest * hidden >= 2**31:
        raise ValueError("checkpoint weight dimensions exceed the TensorRT tensor volume")
    attention = hidden * (2 * data.attention_width + 2 * data.kv_width + 1)
    dense_mlp = data.dense_layers * 3 * hidden * data.dense_intermediate_size
    routed_mlp = (
        (num_layers - data.dense_layers) * experts * hidden * (1 + 3 * data.intermediate_size)
    )
    embedding_and_final_norm = (vocab + 1) * hidden
    parameters = embedding_and_final_norm + num_layers * attention + dense_mlp + routed_mlp
    if 2 * parameters > MAX_PLAN_BYTES:
        raise ValueError("BF16 checkpoint weights exceed the native plan limit")
    return data
