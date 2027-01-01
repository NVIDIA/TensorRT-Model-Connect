# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ownership of mono T5-conditioned MusicGen Melody checkpoints."""

from tensorrt_model_connect.model_support import FamilySupport, Variant


def _field_or_default(mapping, key, default):
    if key not in mapping:
        return default
    return mapping[key]


def _is_int(value, expected):
    return type(value) is int and value == expected


def _is_bool(value, expected):
    return type(value) is bool and value is expected


def describe(metadata):
    c = metadata.config
    if not isinstance(c, dict) or c.get("model_type") != "musicgen_melody":
        return None
    d, t, a = (c.get(key) for key in ("decoder", "text_encoder", "audio_encoder"))
    if not all(isinstance(part, dict) for part in (d, t, a)):
        return None
    if not (
        _is_int(_field_or_default(c, "chroma_length", 235), 235)
        and _is_int(_field_or_default(c, "num_chroma", 12), 12)
    ):
        return None
    if not (
        d.get("model_type") == "musicgen_melody_decoder"
        and _is_int(_field_or_default(d, "hidden_size", 1024), 1536)
        and _is_int(_field_or_default(d, "num_hidden_layers", 24), 48)
        and _is_int(_field_or_default(d, "num_attention_heads", 16), 24)
        and _is_int(_field_or_default(d, "ffn_dim", 4096), 6144)
        and _is_int(_field_or_default(d, "num_codebooks", 4), 4)
        and _is_int(_field_or_default(d, "vocab_size", 2048), 2048)
        and _is_int(_field_or_default(d, "audio_channels", 1), 1)
        and _is_int(_field_or_default(d, "bos_token_id", 2048), 2048)
        and _is_int(_field_or_default(d, "pad_token_id", 2048), 2048)
        and _is_int(_field_or_default(d, "max_position_embeddings", 2048), 2048)
        and _field_or_default(d, "activation_function", "gelu") == "gelu"
        and _is_bool(_field_or_default(d, "scale_embedding", False), False)
        and _is_bool(_field_or_default(d, "add_cross_attention", False), False)
    ):
        return None
    if not (
        t.get("model_type") == "t5"
        and _is_int(_field_or_default(t, "d_model", 512), 768)
        and _is_int(_field_or_default(t, "num_layers", 6), 12)
        and _is_int(_field_or_default(t, "num_heads", 8), 12)
        and _is_int(_field_or_default(t, "d_kv", 64), 64)
        and _is_int(_field_or_default(t, "d_ff", 2048), 3072)
        and _is_int(_field_or_default(t, "vocab_size", 32128), 32128)
        and _field_or_default(t, "feed_forward_proj", "relu") == "relu"
        and _field_or_default(t, "dense_act_fn", "relu") == "relu"
        and _is_bool(_field_or_default(t, "is_gated_act", False), False)
    ):
        return None
    if not (
        a.get("model_type") == "encodec"
        and _is_int(_field_or_default(a, "audio_channels", 1), 1)
        and _is_int(_field_or_default(a, "sampling_rate", 24000), 32000)
        and _is_int(_field_or_default(a, "hidden_size", 128), 128)
        and _is_int(_field_or_default(a, "codebook_size", 1024), 2048)
    ):
        return None
    return FamilySupport(
        ("text_to_audio",),
        "text_to_audio",
        "fp16",
        variants=(
            Variant(precision="fp16"),
            Variant(precision="fp32"),
            Variant(precision="fp16", quantization="fp8"),
        ),
    )
