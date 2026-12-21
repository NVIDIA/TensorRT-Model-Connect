# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass
import math


def _integer(data, name, alias=None):
    value = data.get(name, data.get(alias))
    if type(value) is not int or not 0 < value < 2**31:
        raise ValueError(f"xlstm requires a positive integer for {name}")
    if alias in data and data[alias] != value:
        raise ValueError(f"xlstm conflicting values for {name} and {alias}")
    return value


def _positive(data, name, default):
    value = data.get(name, default)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"xlstm requires a finite positive number for {name}")
    return value


def _token(data, name, vocab):
    value = data.get(name)
    if type(value) is not int or not 0 <= value < vocab:
        raise ValueError(f"xlstm token {name} is outside the vocabulary")
    return value


@dataclass(frozen=True)
class Config:
    hidden: int
    layers: int
    heads: int
    query_head: int
    value_head: int
    intermediate: int
    vocab: int
    norm_eps: float
    cell_eps: float
    gate_cap: float
    logit_cap: float
    bos: int
    eos: int
    prepend_bos: bool

    @property
    def state_shapes(self):
        return (
            (self.heads, self.query_head, self.value_head),
            (self.heads, self.query_head, 1),
            (self.heads, 1, 1),
        )

    @classmethod
    def from_hf(cls, data):
        if data.get("model_type") != "xlstm":
            raise ValueError("xlstm requires an xLSTM configuration")
        layout = {
            "weight_mode": "single",
            "use_bias": False,
            "tie_word_embeddings": False,
            "inference_state_dtype": "float32",
            "add_qk_norm": False,
            "add_out_norm": True,
            "add_post_blocks_norm": True,
            "add_post_norm": False,
        }
        for name, expected in layout.items():
            if data.get(name, expected) != expected:
                raise ValueError(f"xlstm requires {name}={expected!r}")
        hidden = _integer(data, "hidden_size", "embedding_dim")
        layers = _integer(data, "num_hidden_layers", "num_blocks")
        heads = _integer(data, "num_heads")
        vocab = _integer(data, "vocab_size")
        query = int(hidden * _positive(data, "qk_dim_factor", 0.5))
        value = int(hidden * _positive(data, "v_dim_factor", 1.0))
        if not query or not value or query % heads or value % heads:
            raise ValueError("xlstm projection widths must divide into whole heads")
        if data.get("head_dim", value // heads) != value // heads:
            raise ValueError("xlstm head_dim disagrees with the value projection")
        multiple = _integer({"multiple": data.get("ffn_round_up_to_multiple_of", 64)}, "multiple")
        intermediate = (
            math.ceil(hidden * _positive(data, "ffn_proj_factor", 2.667) / multiple) * multiple
        )
        prepend_bos = data.get("force_bos_token_insert", True)
        if type(prepend_bos) is not bool:
            raise ValueError("xlstm requires a boolean force_bos_token_insert")
        return cls(
            hidden,
            layers,
            heads,
            query // heads,
            value // heads,
            intermediate,
            vocab,
            _positive(data, "norm_eps", 1e-6),
            _positive(data, "eps", data.get("cell_norm_eps", 1e-6)),
            _positive(data, "gate_soft_cap", 15.0),
            _positive(data, "output_logit_soft_cap", 30.0),
            _token(data, "bos_token_id", vocab),
            _token(data, "eos_token_id", vocab),
            prepend_bos,
        )
