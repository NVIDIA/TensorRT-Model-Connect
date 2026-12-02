# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration of the EuroBERT token classification graph."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_FP32_MIN_NORMAL = float.fromhex("0x1p-126")
_FP32_MAX = float.fromhex("0x1.fffffep127")


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate EuroBERT config key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class ModelConfig:
    hidden_size: int
    num_attention_heads: int
    head_dim: int
    intermediate_size: int
    num_hidden_layers: int
    max_position_embeddings: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    labels: tuple[str, ...]

    @classmethod
    def from_dir(cls, model_dir: Path) -> ModelConfig:
        data = json.loads(
            (model_dir / "config.json").read_text(encoding="utf-8"), object_pairs_hook=_unique_keys
        )
        if data.get("model_type") != "eurobert" or data.get("architectures") != [
            "EuroBertForTokenClassification"
        ]:
            raise ValueError("expected a EuroBertForTokenClassification checkpoint")

        def positive_int(key: str) -> int:
            value = data.get(key)
            if type(value) is not int or not 0 < value <= 2**31 - 1:
                raise ValueError(f"invalid EuroBERT {key}")
            return value

        def fp32_float(key: str, minimum: float) -> float:
            value = data.get(key)
            if type(value) not in (int, float) or not minimum <= value <= _FP32_MAX:
                raise ValueError(f"invalid EuroBERT {key}")
            return float(value)

        hidden = positive_int("hidden_size")
        heads = positive_int("num_attention_heads")
        head_dim = positive_int("head_dim")
        if (
            heads != positive_int("num_key_value_heads")
            or hidden != heads * head_dim
            or head_dim % 2
        ):
            raise ValueError("expected equal query and KV heads with even head dimension")
        if (
            data.get("hidden_act") != "silu"
            or data.get("attention_bias", False) is not False
            or data.get("mlp_bias", False) is not False
            or data.get("rope_scaling") is not None
            or data.get("rope_parameters") is not None
        ):
            raise ValueError("expected bias-free SiLU encoder with standard RoPE")
        mapping = data.get("id2label")
        if (
            not isinstance(mapping, dict)
            or not mapping
            or mapping.keys() != {str(i) for i in range(len(mapping))}
            or any(not isinstance(label, str) or not label for label in mapping.values())
            or len(set(mapping.values())) != len(mapping)
        ):
            raise ValueError("expected distinct labels indexed by consecutive token class IDs")
        return cls(
            hidden,
            heads,
            head_dim,
            positive_int("intermediate_size"),
            positive_int("num_hidden_layers"),
            positive_int("max_position_embeddings"),
            positive_int("vocab_size"),
            fp32_float("rms_norm_eps", _FP32_MIN_NORMAL),
            fp32_float("rope_theta", 1.0),
            tuple(mapping[str(i)] for i in range(len(mapping))),
        )
