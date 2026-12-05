# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Architecture fields for the dense, parallel-residual Cohere causal decoder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .checkpoint_json import decode_object


@dataclass(frozen=True)
class CohereConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    layer_norm_eps: float
    logit_scale: float
    rope_theta: float
    bos_token_id: int
    eos_token_ids: tuple[int, ...]

    @property
    def attention_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim


def _positive_int(raw: dict, name: str) -> int:
    value = raw.get(name)
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError(f"Cohere {name} must be a positive int32")
    return value


def _positive_number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not float.fromhex("0x1p-126") <= value <= 3.4028235e38:
        raise ValueError(f"Cohere {name} must be finite, positive and normal in FP32")
    return float(value)


def _token_id(value: object, vocab: int, name: str) -> int:
    if type(value) is not int or not 0 <= value < vocab:
        raise ValueError(f"Cohere {name} must identify a vocabulary entry")
    return value


def load_config(model_dir: Path) -> CohereConfig:
    raw = decode_object((model_dir / "config.json").read_text(encoding="utf-8"))
    if raw.get("model_type") != "cohere" or raw.get("architectures") != ["CohereForCausalLM"]:
        raise ValueError("Cohere requires a CohereForCausalLM checkpoint")
    # Each field is read with the Transformers CohereConfig default.
    if (
        raw.get("hidden_act", "silu") != "silu"
        or raw.get("attention_bias", False) is not False
        or raw.get("use_qk_norm", False) is not False
        or raw.get("tie_word_embeddings", True) is not True
        or raw.get("pretraining_tp", 1) != 1
    ):
        raise ValueError(
            "Cohere requires SiLU, bias-free attention without QK norm, and tied embeddings"
        )
    for field in ("rope_scaling", "quantization_config", "sliding_window"):
        if raw.get(field) is not None:
            raise ValueError(f"Cohere does not support {field}")
    # Transformers 5 serializes the default rotary settings as rope_parameters.
    rope = raw.get("rope_parameters")
    # Transformers falls back to CohereConfig.default_theta.
    theta = raw.get("rope_theta", 500000.0)
    if rope is not None:
        if (
            not isinstance(rope, dict)
            or rope.get("rope_type", "default") != "default"
            or set(rope) - {"rope_type", "rope_theta"}
        ):
            raise ValueError("Cohere supports only default RoPE")
        theta = rope.get("rope_theta", theta)

    width = _positive_int(raw, "hidden_size")
    heads = _positive_int(raw, "num_attention_heads")
    kv_heads = raw.get("num_key_value_heads", heads)
    if type(kv_heads) is not int or not 0 < kv_heads <= heads or heads % kv_heads:
        raise ValueError("Cohere query heads must divide into key/value heads")
    if width % heads:
        raise ValueError("Cohere hidden_size must divide into attention heads")
    head_dim = width // heads
    if head_dim % 2:
        raise ValueError("Cohere rotary head dimension must be even")

    vocab = _positive_int(raw, "vocab_size")
    eos = raw.get("eos_token_id")
    if type(eos) is int:
        eos = [eos]
    if (
        not isinstance(eos, list)
        or not eos
        or len(eos) > vocab
        or any(type(token) is not int or not 0 <= token < vocab for token in eos)
        or len(set(eos)) != len(eos)
    ):
        raise ValueError("Cohere eos_token_id must identify distinct vocabulary entries")

    return CohereConfig(
        vocab_size=vocab,
        hidden_size=width,
        intermediate_size=_positive_int(raw, "intermediate_size"),
        num_hidden_layers=_positive_int(raw, "num_hidden_layers"),
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        max_position_embeddings=_positive_int(raw, "max_position_embeddings"),
        layer_norm_eps=_positive_number(raw.get("layer_norm_eps", 1e-5), "layer_norm_eps"),
        logit_scale=_positive_number(raw.get("logit_scale", 0.0625), "logit_scale"),
        rope_theta=_positive_number(theta, "rope_theta"),
        bos_token_id=_token_id(raw.get("bos_token_id", 5), vocab, "bos_token_id"),
        eos_token_ids=tuple(eos),
    )
