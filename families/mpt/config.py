# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and weight layout of the original causal, ALiBi MPT decoder."""

import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MptConfig:
    width: int
    heads: int
    layers: int
    intermediate: int
    context: int
    vocabulary: int
    alibi_bias_max: int
    eos: int


def read_json(path):
    return parse_json(path.read_text(encoding="utf-8"), path.name)


def parse_json(source, name):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"{name} contains a duplicate JSON key")
        return result

    result = json.loads(source, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError(f"{name} must contain a JSON object")
    return result


def integer(raw, key, lo, hi):
    value = raw.get(key)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"MPT {key} must be an integer in [{lo}, {hi}]")
    return value


def require(raw, key, expected):
    if (
        not isinstance(raw, dict)
        or key not in raw
        or type(raw[key]) is not type(expected)
        or raw[key] != expected
    ):
        raise ValueError(f"MPT requires {key}={expected!r}")


def reject_unknown(raw, allowed, section):
    extra = raw.keys() - allowed
    if extra:
        raise ValueError(f"MPT {section} has unsupported options: {', '.join(sorted(extra))}")


def parse_config(raw):
    reject_unknown(
        raw,
        {
            "_name_or_path",
            "_commit_hash",
            "architectures",
            "attn_config",
            "auto_map",
            "d_model",
            "emb_pdrop",
            "embedding_fraction",
            "eos_token_id",
            "ffn_config",
            "expansion_ratio",
            "init_config",
            "init_device",
            "learned_pos_emb",
            "logit_scale",
            "max_seq_len",
            "model_type",
            "n_heads",
            "n_layers",
            "no_bias",
            "norm_type",
            "resid_pdrop",
            "tokenizer_name",
            "torch_dtype",
            "transformers_version",
            "use_cache",
            "verbose",
            "vocab_size",
            "tie_word_embeddings",
            "layer_norm_epsilon",
        },
        "configuration",
    )
    require(raw, "model_type", "mpt")
    if raw.get("architectures") not in (["MPTForCausalLM"], ["MptForCausalLM"]):
        raise ValueError("MPT requires a causal language-model checkpoint")
    require(raw, "no_bias", True)
    if raw.get("norm_type") not in ("layernorm", "low_precision_layernorm"):
        raise ValueError("MPT requires layer normalization")
    if raw.get("logit_scale") is not None:
        raise ValueError("MPT does not support logit_scale")
    for key, expected in (("embedding_fraction", 1.0), ("layer_norm_epsilon", 1e-5)):
        if key in raw:
            require(raw, key, expected)
    if "ffn_config" in raw:
        raise ValueError("MPT does not support ffn_config overrides")
    if "tie_word_embeddings" in raw:
        require(raw, "tie_word_embeddings", True)
    attention = raw.get("attn_config")
    if not isinstance(attention, dict):
        raise ValueError("MPT requires an attn_config object")
    reject_unknown(
        attention,
        {
            "alibi",
            "alibi_bias_max",
            "attn_impl",
            "attn_pdrop",
            "attn_type",
            "qk_ln",
            "prefix_lm",
            "attn_uses_sequence_id",
            "clip_qkv",
            "softmax_scale",
            "sliding_window_size",
            "rope",
        },
        "attention configuration",
    )
    for key, value in {
        "alibi": True,
        "attn_type": "multihead_attention",
        "qk_ln": False,
        "prefix_lm": False,
        "attn_uses_sequence_id": False,
        "clip_qkv": None,
        "softmax_scale": None,
    }.items():
        require(attention, key, value)
    for key, expected in (("sliding_window_size", -1), ("rope", False)):
        if key in attention:
            require(attention, key, expected)
    width = integer(raw, "d_model", 1, 8192)
    heads = integer(raw, "n_heads", 1, min(width, 128))
    layers = integer(raw, "n_layers", 1, 64)
    context = integer(raw, "max_seq_len", 1, 2048)
    vocabulary = integer(raw, "vocab_size", 1, 131072)
    if width % heads:
        raise ValueError("MPT d_model must be divisible by n_heads")
    return MptConfig(
        width,
        heads,
        layers,
        width * integer(raw, "expansion_ratio", 1, 8),
        context,
        vocabulary,
        integer(attention, "alibi_bias_max", 1, 32),
        integer(raw, "eos_token_id", 0, vocabulary - 1),
    )


def weight_shapes(config):
    width = config.width
    shapes = {
        "transformer.wte.weight": (config.vocabulary, width),
        "transformer.norm_f.weight": (width,),
    }
    for index in range(config.layers):
        prefix = f"transformer.blocks.{index}."
        shapes.update(
            {
                prefix + "norm_1.weight": (width,),
                prefix + "norm_2.weight": (width,),
                prefix + "attn.Wqkv.weight": (3 * width, width),
                prefix + "attn.out_proj.weight": (width, width),
                prefix + "ffn.up_proj.weight": (config.intermediate, width),
                prefix + "ffn.down_proj.weight": (width, config.intermediate),
            }
        )
    return shapes


def attention_constants(config, length):
    """One causal distance matrix broadcasts across a vector of per-head slopes."""
    power_of_two = 1 << (config.heads - 1).bit_length()
    exponents = np.arange(1, power_of_two + 1) * (-config.alibi_bias_max / power_of_two)
    slopes = np.exp2(exponents).astype(np.float32)
    if power_of_two != config.heads:
        slopes = np.concatenate((slopes[1::2], slopes[::2]))[: config.heads]
    positions = np.arange(length, dtype=np.float32)
    distance = positions[None, :] - positions[:, None]
    distance[distance > 0] = -np.inf
    return distance[None, :, :], slopes[:, None, None]


def sequence_limit(config, requested):
    context = config.context if requested is None else requested
    if type(context) is not int or not 1 <= context <= config.context:
        raise ValueError(f"MPT max_sequence_length must be an integer in [1, {config.context}]")
    return context
