# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the TAPAS WTQ inference topology before loading weights."""

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

TYPE_VOCAB_SIZES = (3, 256, 256, 2, 256, 256, 10)
AGGREGATION_LABELS = ("NONE", "SUM", "AVERAGE", "COUNT")


def _integer(data: dict, name: str, limit: int, minimum: int = 1) -> int:
    value = data.get(name)
    if type(value) is not int or not minimum <= value <= limit:
        raise ValueError(f"TAPAS {name} must be an integer in [{minimum}, {limit}]")
    return value


def _positive_float32(data: dict, name: str, default: float) -> float:
    value = data.get(name, default)
    if type(value) not in (int, float) or not 0 < value <= 3.4028234663852886e38:
        raise ValueError(f"TAPAS {name} must be a positive finite float32")
    rounded = struct.unpack("<f", struct.pack("<f", value))[0]
    if rounded == 0 or not math.isfinite(rounded):
        raise ValueError(f"TAPAS {name} must be a positive finite float32")
    return rounded


def _require(data: dict, name: str, expected, default=None) -> None:
    value = data.get(name, default)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"TAPAS {name} must be {expected!r}")


@dataclass(frozen=True)
class TapasConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    max_position_embeddings: int
    max_num_rows: int
    max_num_columns: int
    layer_norm_eps: float
    temperature: float

    @classmethod
    def parse(cls, data: dict) -> "TapasConfig":
        if not isinstance(data, dict):
            raise ValueError("TAPAS config must be a JSON object")
        _require(data, "model_type", "tapas")
        _require(data, "architectures", ["TapasForQuestionAnswering"])
        _require(data, "hidden_act", "gelu", "gelu")
        _require(data, "pad_token_id", 0, 0)
        _require(data, "reset_position_index_per_cell", True, True)
        _require(data, "select_one_column", True, True)
        _require(data, "allow_empty_column_selection", False, False)
        _require(data, "num_aggregation_labels", 4)
        _require(data, "no_aggregation_label_index", 0)
        _require(data, "aggregation_labels", dict(zip(map(str, range(4)), AGGREGATION_LABELS)))
        type_sizes = data.get("type_vocab_sizes", list(TYPE_VOCAB_SIZES))
        if (
            type(type_sizes) is not list
            or any(type(size) is not int for size in type_sizes)
            or tuple(type_sizes) != TYPE_VOCAB_SIZES
        ):
            raise ValueError("TAPAS type_vocab_sizes must match the seven WTQ token types")

        hidden_size = _integer(data, "hidden_size", 768)
        heads = _integer(data, "num_attention_heads", 12)
        if hidden_size % heads:
            raise ValueError("TAPAS num_attention_heads must divide hidden_size")
        return cls(
            vocab_size=_integer(data, "vocab_size", 30522),
            hidden_size=hidden_size,
            intermediate_size=_integer(data, "intermediate_size", 3072),
            num_hidden_layers=_integer(data, "num_hidden_layers", 12),
            num_attention_heads=heads,
            max_position_embeddings=_integer(data, "max_position_embeddings", 1024, 4),
            max_num_rows=_integer(data, "max_num_rows", 64, 2),
            max_num_columns=_integer(data, "max_num_columns", 32, 2),
            layer_norm_eps=_positive_float32(data, "layer_norm_eps", 1e-12),
            temperature=_positive_float32(data, "temperature", 1.0),
        )


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"TAPAS config contains duplicate key {key!r}")
        data[key] = value
    return data


def read_config(path: Path) -> TapasConfig:
    return TapasConfig.parse(
        json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    )
