# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the T5Gemma checkpoint and bounded batch-one profile."""

from dataclasses import dataclass
import json
import numpy as np


_FP32_MIN = float(np.finfo(np.float32).tiny)
_FP32_MAX = float(np.finfo(np.float32).max)


@dataclass(frozen=True)
class ModuleConfig:
    hidden: int
    ffn: int
    vocab: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: tuple[str, ...]
    window: int
    epsilon: float
    theta: float
    scale: float
    attention_cap: float | None

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim


@dataclass(frozen=True)
class Config:
    encoder: ModuleConfig
    decoder: ModuleConfig
    sequence_length: int
    decoder_start: int
    eos: tuple[int, ...]
    pad: int
    logit_cap: float | None


def _positive_int(config, name):
    value = config.get(name)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_number(config, name, *, optional=False, default=None):
    value = config.get(name, default)
    if optional and value is None:
        return None
    if type(value) not in (float, int) or not _FP32_MIN <= value <= _FP32_MAX:
        raise ValueError(f"{name} must be a positive normal FP32 number")
    return float(value)


def _module(config, sequence_length, *, decoder):
    if not isinstance(config, dict) or config.get("model_type") != "t5_gemma_module":
        raise ValueError("expected a t5_gemma_module configuration")
    if config.get("is_decoder", False) is not decoder:
        raise ValueError("unexpected is_decoder value")
    if config.get("attention_bias", False) is not False:
        raise ValueError("attention_bias is unsupported")
    if config.get("hidden_activation") != "gelu_pytorch_tanh":
        raise ValueError("unsupported hidden_activation")
    if config.get("rope_scaling") is not None or config.get("rope_parameters") is not None:
        raise ValueError("rope_scaling and rope_parameters are unsupported")
    if _positive_int(config, "max_position_embeddings") < sequence_length:
        raise ValueError("max_position_embeddings is smaller than the requested sequence length")
    layers = config.get("layer_types")
    if not isinstance(layers, list) or len(layers) != _positive_int(config, "num_hidden_layers"):
        raise ValueError("layer_types count must match num_hidden_layers")
    if any(layer not in ("sliding_attention", "full_attention") for layer in layers):
        raise ValueError("unsupported layer_types entry")
    heads = _positive_int(config, "num_attention_heads")
    kv_heads = _positive_int(config, "num_key_value_heads")
    head_dim = _positive_int(config, "head_dim")
    if heads % kv_heads:
        raise ValueError("num_key_value_heads must divide num_attention_heads")
    if head_dim % 2:
        raise ValueError("head_dim must be even for rotary embeddings")
    window = _positive_int(config, "sliding_window")
    if window >= 2**31:
        raise ValueError("sliding_window exceeds the INT32 mask range")
    theta = _positive_number(config, "rope_theta")
    if theta < 1.0:
        raise ValueError("rope_theta must be at least 1 to keep rotary frequencies bounded")
    return ModuleConfig(
        hidden=_positive_int(config, "hidden_size"),
        ffn=_positive_int(config, "intermediate_size"),
        vocab=_positive_int(config, "vocab_size"),
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        layers=tuple(layers),
        window=window,
        epsilon=_positive_number(config, "rms_norm_eps"),
        theta=theta,
        scale=_positive_number(config, "query_pre_attn_scalar") ** -0.5,
        attention_cap=_positive_number(
            config, "attn_logit_softcapping", optional=True, default=50.0
        ),
    )


def _token(value, vocab_size, name):
    if type(value) is not int or not 0 <= value < vocab_size:
        raise ValueError(f"{name} must be a valid vocabulary ID")
    return value


def parse_config(config, generation, sequence_length):
    if (
        config.get("model_type") != "t5gemma"
        or config.get("architectures") != ["T5GemmaForConditionalGeneration"]
        or config.get("is_encoder_decoder") is not True
        or config.get("tie_word_embeddings", True) is not True
    ):
        raise ValueError("expected an encoder-decoder T5Gemma conditional generation checkpoint")
    if type(sequence_length) is not int or not 1 <= sequence_length <= 512:
        raise ValueError("T5Gemma max_sequence_length must be in [1, 512]")
    encoder = _module(config.get("encoder"), sequence_length, decoder=False)
    decoder = _module(config.get("decoder"), sequence_length, decoder=True)
    cross_hidden = _positive_int(config["decoder"], "cross_attention_hidden_size")
    if cross_hidden != encoder.hidden:
        raise ValueError("cross_attention_hidden_size must equal the encoder hidden size")
    if encoder.vocab != decoder.vocab:
        raise ValueError("encoder and decoder must share the tokenizer vocabulary")
    vocab = decoder.vocab
    start = generation.get("decoder_start_token_id", config.get("decoder_start_token_id"))
    if start is None:
        start = generation.get("bos_token_id", config.get("bos_token_id"))
    eos = generation.get("eos_token_id", config.get("eos_token_id"))
    if not isinstance(eos, list):
        eos = [eos]
    if not eos:
        raise ValueError("eos_token_id requires at least one vocabulary ID")
    eos_ids = tuple(dict.fromkeys(_token(value, vocab, "eos_token_id") for value in eos))
    return Config(
        encoder=encoder,
        decoder=decoder,
        sequence_length=sequence_length,
        decoder_start=_token(start, vocab, "decoder_start_token_id"),
        eos=eos_ids,
        pad=_token(
            generation.get("pad_token_id", config.get("pad_token_id")), vocab, "pad_token_id"
        ),
        logit_cap=_positive_number(
            config["decoder"], "final_logit_softcapping", optional=True, default=30.0
        ),
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate T5Gemma JSON field: {key}")
        result[key] = value
    return result


def parse_json_object(text):
    value = json.loads(text, object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError("T5Gemma configuration must be a JSON object")
    return value
