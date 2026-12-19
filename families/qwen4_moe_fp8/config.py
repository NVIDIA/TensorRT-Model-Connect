# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The geometry and arithmetic contract of the Qwen4 35B A3B FP8 checkpoint."""

from dataclasses import dataclass
import math


WIDTH = 2048
STREAMS = 4
CHANNELS = WIDTH * STREAMS
MIX_RANK = 256
VOCABULARY = 248320
EXPERTS = 256
EXPERTS_PER_TOKEN = 8
EXPERT_WIDTH = 512
LAYERS = ("linear_attention", "linear_attention", "linear_attention", "full_attention") * 10
PLE_LAYER = 1
PLE_SHARDS = 128
PLE_NGRAM = 3
PLE_HEADS = 8
PLE_VOCAB_START = 10000000
PLE_ALIGNMENT = 512
PLE_TAPS = 4
ATTENTION_HEADS = 16
KV_HEADS = 2
ATTENTION_WIDTH = 256
INDEX_HEADS = 4
INDEX_WIDTH = 128
INDEX_GROUP = 4
INDEX_BUDGET = 2048
LINEAR_KEY_HEADS = 16
LINEAR_VALUE_HEADS = 32
LINEAR_WIDTH = 128
LINEAR_TAPS = 4
ROPE_WIDTH = 64
ROPE_THETA = 10000000


def _object(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _require_values(raw, expected):
    for field, wanted in expected.items():
        actual = raw.get(field)
        if type(actual) is not type(wanted) or actual != wanted:
            raise ValueError(f"Unsupported Qwen4 FP8 {field}: {actual!r}")
        if isinstance(wanted, list) and any(
            type(value) is not type(target) for value, target in zip(actual, wanted, strict=True)
        ):
            raise ValueError(f"Invalid value type in Qwen4 FP8 {field}")


@dataclass(frozen=True)
class DecoderConfig:
    layer_types: tuple[str, ...]
    eos_token_id: int
    rms_norm_eps: float
    norm_topk_prob: bool

    @classmethod
    def from_hf(cls, raw):
        _require_values(
            _object(raw, "config"),
            {
                "model_type": "qwen4_moe",
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "language_model_only": False,
                "tie_word_embeddings": False,
            },
        )
        _require_values(
            _object(raw.get("quantization_config"), "quantization_config"),
            {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_per_tensor": False,
                "act_per_tensor": False,
                "weight_block_size": [128, 128],
                "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
            },
        )
        text = _object(raw.get("text_config"), "text_config")
        _require_values(
            text,
            {
                "model_type": "qwen4_moe_text",
                "hidden_size": WIDTH,
                "vocab_size": VOCABULARY,
                "num_hidden_layers": len(LAYERS),
                "layer_types": list(LAYERS),
                "num_attention_heads": ATTENTION_HEADS,
                "num_key_value_heads": KV_HEADS,
                "head_dim": ATTENTION_WIDTH,
                "hc_count": STREAMS,
                "hc_lowrank": MIX_RANK,
                "num_experts": EXPERTS,
                "num_experts_per_tok": EXPERTS_PER_TOKEN,
                "moe_intermediate_size": EXPERT_WIDTH,
                "shared_expert_intermediate_size": EXPERT_WIDTH,
                "linear_num_key_heads": LINEAR_KEY_HEADS,
                "linear_num_value_heads": LINEAR_VALUE_HEADS,
                "linear_key_head_dim": LINEAR_WIDTH,
                "linear_value_head_dim": LINEAR_WIDTH,
                "linear_conv_kernel_dim": LINEAR_TAPS,
                "indexer_n_heads": INDEX_HEADS,
                "indexer_kv_heads": 1,
                "indexer_head_dim": INDEX_WIDTH,
                "indexer_compress_ratio": INDEX_GROUP,
                "indexer_budget": INDEX_BUDGET,
                "ple_layer_ids": [PLE_LAYER + 1],
                "ple_embed_dim": WIDTH,
                "ngram_size": PLE_NGRAM,
                "heads_per_ngram": PLE_HEADS,
                "ngram_vocab_size_base": PLE_VOCAB_START,
                "make_ngram_vocab_size_divisible_by": PLE_ALIGNMENT,
                "split_ngram_parts": PLE_SHARDS,
                "ple_conv_kernel_size": PLE_TAPS,
                "max_position_embeddings": 1048576,
                "attention_bias": False,
                "hidden_act": "silu",
                "output_gate_type": "sigmoid",
            },
        )
        _require_values(
            _object(text.get("rope_parameters"), "rope_parameters"),
            {
                "rope_type": "default",
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "partial_rotary_factor": ROPE_WIDTH / ATTENTION_WIDTH,
                "rope_theta": ROPE_THETA,
            },
        )
        normalize = text.get("norm_topk_prob", True)
        if type(normalize) is not bool:
            raise ValueError("norm_topk_prob must be a boolean")
        eps = text.get("rms_norm_eps", 1e-6)
        if type(eps) not in (int, float) or not 1e-38 <= eps <= 1.0 or not math.isfinite(eps):
            raise ValueError("rms_norm_eps must be positive and representable as normal FP32")
        eos = text.get("eos_token_id")
        if type(eos) is not int or not 0 <= eos < VOCABULARY:
            raise ValueError("eos_token_id must be within the token embedding table")
        return cls(LAYERS, eos, float(eps), normalize)
