# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration, geometry, tokenizer, and schedule contracts for GLM-Image.

This module uses only the Python standard library so dependency-free CPU support
tests can exercise every validation rule without importing TensorRT or NumPy.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_IMAGE_HEIGHT = 1024
DEFAULT_IMAGE_WIDTH = 1024
DEFAULT_MAX_SEQUENCE_LENGTH = 2048
DEFAULT_NUM_STEPS = 50
DEFAULT_CFG_SCALE = 1.5
# GlmImagePipeline passes do_sample=True by default; omitted sampling params fall back to
# Transformers GenerationConfig defaults (temperature=1.0, top_p=1.0, top_k=50).
PIPELINE_DEFAULT_DO_SAMPLE = True
TRANSFORMERS_DEFAULT_TEMPERATURE = 1.0
TRANSFORMERS_DEFAULT_TOP_P = 1.0
TRANSFORMERS_DEFAULT_TOP_K = 50

MAX_RUNTIME_IMAGE_DIM = 8192
MAX_RUNTIME_GLYPH_SEQ_LEN = 32768
MAX_RUNTIME_AR_SEQ_LEN = 131072

EXPECTED_SPLIT_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_INT32_MAX = (1 << 31) - 1
_FLOAT32_MAX = 3.4028234663852886e38
_CANONICAL_UINT_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")

_GLYPH_PATTERNS = (
    re.compile(r"'([^']*)'"),
    re.compile(r"\u201c([^\u201c\u201d]*)\u201d"),
    re.compile(r'"([^"]*)"'),
    re.compile(r"\u300c([^\u300c\u300d]*)\u300d"),
)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_lone_surrogates(value: Any, *, context: str) -> None:
    if isinstance(value, str):
        for ch in value:
            if 0xD800 <= ord(ch) <= 0xDFFF:
                raise ValueError(f"{context} contains unpaired Unicode surrogate")
    elif isinstance(value, list):
        for item in value:
            _reject_lone_surrogates(item, context=context)
    elif isinstance(value, dict):
        for k, v in value.items():
            _reject_lone_surrogates(k, context=context)
            _reject_lone_surrogates(v, context=context)


def parse_json_object_bytes(raw_bytes: bytes, context: str) -> dict[str, Any]:
    """Parse UTF-8 JSON bytes into a dict while rejecting duplicate keys and lone surrogates."""
    raw = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(raw, dict):
        raise ValueError(f"{context} must contain a JSON object")
    _reject_lone_surrogates(raw, context=context)
    return raw


def load_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON object while rejecting duplicate keys, lone surrogates, and non-object roots."""
    if not path.is_file():
        raise FileNotFoundError(f"GLM-Image checkpoint is missing {path}")
    return parse_json_object_bytes(path.read_bytes(), str(path))


def require_bool(obj: dict[str, Any], key: str, *, context: str) -> bool:
    if key not in obj:
        raise ValueError(f"{context} is missing required boolean key {key!r}")
    value = obj[key]
    if not isinstance(value, bool):
        raise ValueError(f"{context}.{key} must be a boolean, got {type(value).__name__}")
    return value


def require_int(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    minimum: int = 0,
    maximum: int = _INT32_MAX,
) -> int:
    if key not in obj:
        raise ValueError(f"{context} is missing required integer key {key!r}")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context}.{key} must be an integer, got {type(value).__name__}")
    if value < minimum or value > maximum:
        raise ValueError(f"{context}.{key}={value} must be in [{minimum}, {maximum}]")
    return value


def require_float(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in obj:
        raise ValueError(f"{context} is missing required number key {key!r}")
    value = obj[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}.{key} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or abs(result) > _FLOAT32_MAX:
        raise ValueError(f"{context}.{key}={value!r} must be a finite float32")
    if strictly_positive:
        narrowed = struct.unpack("<f", struct.pack("<f", result))[0]
        if result <= 0.0 or not math.isfinite(narrowed) or narrowed <= 0.0:
            raise ValueError(f"{context}.{key}={result} must be > 0 in float32")
    if minimum is not None and result < minimum:
        raise ValueError(f"{context}.{key}={result} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{context}.{key}={result} must be <= {maximum}")
    return result


def require_str(obj: dict[str, Any], key: str, *, context: str, non_empty: bool = True) -> str:
    if key not in obj:
        raise ValueError(f"{context} is missing required string key {key!r}")
    value = obj[key]
    if not isinstance(value, str):
        raise ValueError(f"{context}.{key} must be a string, got {type(value).__name__}")
    if non_empty and not value:
        raise ValueError(f"{context}.{key} must be non-empty")
    return value


def require_int_list(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    length: int | None = None,
    minimum: int = 1,
) -> tuple[int, ...]:
    if key not in obj:
        raise ValueError(f"{context} is missing required list key {key!r}")
    raw = obj[key]
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{context}.{key} must be a non-empty list of integers")
    if length is not None and len(raw) != length:
        raise ValueError(f"{context}.{key} must have length {length}, got {len(raw)}")
    out: list[int] = []
    for index, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{context}.{key}[{index}] must be an integer")
        if item < minimum or item > _INT32_MAX:
            raise ValueError(f"{context}.{key}[{index}]={item} out of range")
        out.append(item)
    return tuple(out)


def require_float_list(
    obj: dict[str, Any],
    key: str,
    *,
    context: str,
    length: int,
    strictly_positive: bool = False,
) -> tuple[float, ...]:
    if key not in obj:
        raise ValueError(f"{context} is missing required list key {key!r}")
    raw = obj[key]
    if not isinstance(raw, list) or len(raw) != length:
        raise ValueError(f"{context}.{key} must be a list of {length} numbers")
    out: list[float] = []
    for index, item in enumerate(raw):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{context}.{key}[{index}] must be a number")
        val = float(item)
        if not math.isfinite(val) or abs(val) > _FLOAT32_MAX:
            raise ValueError(f"{context}.{key}[{index}]={item!r} must be a finite float32")
        if strictly_positive:
            narrowed = struct.unpack("<f", struct.pack("<f", val))[0]
            if val <= 0.0 or not math.isfinite(narrowed) or narrowed <= 0.0:
                raise ValueError(f"{context}.{key}[{index}]={val} must be > 0 in float32")
        out.append(val)
    return tuple(out)


def _byte_level_alphabet() -> set[str]:
    """Exact 256 single-character strings used by GPT-2 / Hugging Face ByteLevel."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = list(bs)
    extra = 0
    for byte in range(256):
        if byte not in bs:
            bs.append(byte)
            cs.append(256 + extra)
            extra += 1
    return {chr(code) for code in cs}


_BYTE_LEVEL_CHARS = _byte_level_alphabet()


@dataclass(frozen=True)
class ArTextConfig:
    vocab_size: int
    vision_vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: tuple[int, int, int]
    attention_bias: bool
    image_start_token_id: int
    image_end_token_id: int
    eos_token_id: int
    pad_token_id: int

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)


@dataclass(frozen=True)
class ArGenerationDefaults:
    do_sample: bool
    temperature: float
    top_p: float
    top_k: int
    eos_token_id: int


@dataclass(frozen=True)
class ByT5Config:
    vocab_size: int
    d_model: int
    d_kv: int
    d_ff: int
    num_layers: int
    num_heads: int
    relative_attention_num_buckets: int
    relative_attention_max_distance: int
    layer_norm_epsilon: float
    pad_token_id: int
    eos_token_id: int


@dataclass(frozen=True)
class DitConfig:
    patch_size: int
    in_channels: int
    out_channels: int
    num_layers: int
    num_attention_heads: int
    attention_head_dim: int
    text_embed_dim: int
    time_embed_dim: int
    condition_dim: int
    prior_vq_quantizer_codebook_size: int

    @property
    def inner_dim(self) -> int:
        return self.num_attention_heads * self.attention_head_dim


@dataclass(frozen=True)
class VaeConfig:
    in_channels: int
    out_channels: int
    latent_channels: int
    block_out_channels: tuple[int, ...]
    layers_per_block: int
    norm_num_groups: int
    force_upcast: bool
    latents_mean: tuple[float, ...]
    latents_std: tuple[float, ...]

    @property
    def spatial_scale(self) -> int:
        return 1 << (len(self.block_out_channels) - 1)


@dataclass(frozen=True)
class SchedulerConfig:
    num_train_timesteps: int
    base_image_seq_len: int
    max_image_seq_len: int
    base_shift: float
    max_shift: float
    shift: float
    use_dynamic_shifting: bool
    time_shift_type: str


@dataclass(frozen=True)
class PromptTokensConfig:
    bos_token: str
    eos_token: str
    grid_bos_token: str
    grid_eos_token: str
    bos_token_id: int
    eos_token_id: int
    grid_bos_token_id: int
    grid_eos_token_id: int


@dataclass(frozen=True)
class Geometry:
    image_height: int
    image_width: int
    latent_height: int
    latent_width: int
    patch_height: int
    patch_width: int
    token_h: int
    token_w: int
    prev_token_h: int
    prev_token_w: int
    max_ar_seq_len: int
    max_glyph_seq_len: int

    @property
    def image_seq_len(self) -> int:
        return self.patch_height * self.patch_width

    @property
    def preview_tokens(self) -> int:
        return self.prev_token_h * self.prev_token_w

    @property
    def target_tokens(self) -> int:
        return self.token_h * self.token_w

    @property
    def ar_max_new_tokens(self) -> int:
        return self.preview_tokens + self.target_tokens + 1


def validate_model_index(raw: dict[str, Any]) -> None:
    if raw.get("_class_name") != "GlmImagePipeline":
        raise ValueError(f"unsupported pipeline class {raw.get('_class_name')!r}")
    expected = {
        "vision_language_encoder": ["transformers", "GlmImageForConditionalGeneration"],
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "ByT5Tokenizer"],
        "processor": ["transformers", "GlmImageProcessor"],
        "transformer": ["diffusers", "GlmImageTransformer2DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
    }
    for key, spec in expected.items():
        if raw.get(key) != spec:
            raise ValueError(f"model_index.{key} must be {spec!r}, got {raw.get(key)!r}")


def parse_ar_text_config(raw: dict[str, Any]) -> ArTextConfig:
    if raw.get("model_type") != "glm_image":
        raise ValueError(
            f"vision_language_encoder.model_type must be 'glm_image', got {raw.get('model_type')!r}"
        )
    archs = raw.get("architectures")
    if archs is not None and archs != ["GlmImageForConditionalGeneration"]:
        raise ValueError(f"unsupported vision_language_encoder architectures: {archs!r}")
    text = raw.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("vision_language_encoder config must contain a text_config object")
    if text.get("model_type") != "glm_image_text":
        raise ValueError(
            f"text_config.model_type must be 'glm_image_text', got {text.get('model_type')!r}"
        )
    if text.get("hidden_act") != "silu":
        raise ValueError(f"text_config.hidden_act must be 'silu', got {text.get('hidden_act')!r}")
    if "tie_word_embeddings" in raw and raw["tie_word_embeddings"] is not False:
        raise ValueError("tie_word_embeddings must be false")

    hidden_size = require_int(text, "hidden_size", context="text_config", minimum=2, maximum=32768)
    num_heads = require_int(
        text, "num_attention_heads", context="text_config", minimum=1, maximum=256
    )
    num_kv_heads = require_int(
        text, "num_key_value_heads", context="text_config", minimum=1, maximum=num_heads
    )
    if hidden_size % num_heads != 0:
        raise ValueError("text_config.hidden_size must be divisible by num_attention_heads")
    if num_heads % num_kv_heads != 0:
        raise ValueError("text_config.num_attention_heads must be divisible by num_key_value_heads")
    head_dim = hidden_size // num_heads
    if head_dim < 2 or head_dim > 1024 or head_dim % 2 != 0:
        raise ValueError(f"text_config head_dim={head_dim} must be even and in [2, 1024]")
    if "head_dim" in text and text["head_dim"] is not None:
        explicit_hd = require_int(text, "head_dim", context="text_config", minimum=1)
        if explicit_hd != head_dim:
            raise ValueError(
                f"text_config.head_dim={explicit_hd} != hidden_size/num_heads={head_dim}"
            )

    rope = text.get("rope_parameters")
    if not isinstance(rope, dict):
        raise ValueError("text_config must contain a rope_parameters object")
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"unsupported text_config rope_type {rope.get('rope_type')!r}")
    rope_theta = require_float(
        rope, "rope_theta", context="text_config.rope_parameters", strictly_positive=True
    )
    partial_rotary = require_float(
        rope,
        "partial_rotary_factor",
        context="text_config.rope_parameters",
        minimum=0.0,
        maximum=1.0,
        strictly_positive=True,
    )
    rotary_dim = int(head_dim * partial_rotary)
    if (
        rotary_dim <= 0
        or rotary_dim > head_dim
        or rotary_dim % 2 != 0
        or rotary_dim != head_dim * partial_rotary
    ):
        raise ValueError(f"invalid partial_rotary_factor={partial_rotary} for head_dim={head_dim}")
    # Check float32 narrowing and derived inverse frequencies before engine compilation.
    import struct

    theta_f32 = struct.unpack("<f", struct.pack("<f", rope_theta))[0]
    if not math.isfinite(theta_f32) or theta_f32 <= 0.0:
        raise ValueError(f"rope_theta={rope_theta} underflows or is non-finite in float32")
    max_pos_embed = require_int(text, "max_position_embeddings", context="text_config", minimum=1)
    for idx in range(rotary_dim // 2):
        inv_f = 1.0 / (theta_f32 ** (2.0 * idx / float(rotary_dim)))
        if not math.isfinite(inv_f) or inv_f <= 0.0 or not math.isfinite(max_pos_embed * inv_f):
            raise ValueError(
                f"rope_theta={rope_theta} produces non-finite rotary frequency at dim {idx}"
            )
    mrope = require_int_list(
        rope, "mrope_section", context="text_config.rope_parameters", length=3, minimum=1
    )
    if sum(mrope) != rotary_dim // 2:
        raise ValueError(f"mrope_section {mrope} must sum to rotary_dim // 2 = {rotary_dim // 2}")

    attention_bias = True
    if "attention_bias" in text:
        attention_bias = require_bool(text, "attention_bias", context="text_config")
    if not attention_bias:
        raise ValueError("glm_image AR attention requires attention_bias=true")

    vocab_size = require_int(text, "vocab_size", context="text_config", minimum=1)
    vision_vocab_size = require_int(text, "vision_vocab_size", context="text_config", minimum=1)
    if vision_vocab_size > vocab_size:
        raise ValueError("vision_vocab_size cannot exceed vocab_size")

    image_start = require_int(
        raw, "image_start_token_id", context="vlm_config", minimum=0, maximum=vision_vocab_size - 1
    )
    image_end = require_int(
        raw, "image_end_token_id", context="vlm_config", minimum=0, maximum=vision_vocab_size - 1
    )
    eos_id = require_int(
        text, "eos_token_id", context="text_config", minimum=0, maximum=vision_vocab_size - 1
    )
    pad_id = require_int(
        text, "pad_token_id", context="text_config", minimum=0, maximum=vocab_size - 1
    )
    if eos_id != image_end:
        raise ValueError(
            f"text_config.eos_token_id={eos_id} must match image_end_token_id={image_end}"
        )

    return ArTextConfig(
        vocab_size=vocab_size,
        vision_vocab_size=vision_vocab_size,
        hidden_size=hidden_size,
        intermediate_size=require_int(text, "intermediate_size", context="text_config", minimum=1),
        num_hidden_layers=require_int(
            text, "num_hidden_layers", context="text_config", minimum=1, maximum=256
        ),
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        max_position_embeddings=require_int(
            text, "max_position_embeddings", context="text_config", minimum=1
        ),
        rms_norm_eps=require_float(
            text, "rms_norm_eps", context="text_config", strictly_positive=True
        ),
        rope_theta=rope_theta,
        partial_rotary_factor=partial_rotary,
        mrope_section=(mrope[0], mrope[1], mrope[2]),
        attention_bias=attention_bias,
        image_start_token_id=image_start,
        image_end_token_id=image_end,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )


def parse_ar_generation_config(path: Path, ar_config: ArTextConfig) -> ArGenerationDefaults:
    if not path.is_file():
        raise FileNotFoundError(f"GLM-Image checkpoint is missing {path}")
    raw = load_json_object(path)
    _ALLOWED_GEN_KEYS = frozenset(
        {
            "_from_model_config",
            "transformers_version",
            "do_sample",
            "temperature",
            "top_p",
            "top_k",
            "eos_token_id",
            "pad_token_id",
            "bos_token_id",
            "use_cache",
        }
    )
    _NOOP_GEN_DEFAULTS: dict[str, tuple[Any, ...]] = {
        "repetition_penalty": (None, 1, 1.0),
        "encoder_repetition_penalty": (None, 1, 1.0),
        "no_repeat_ngram_size": (None, 0),
        "num_beams": (None, 1),
        "num_beam_groups": (None, 1),
        "typical_p": (None, 1, 1.0),
        "min_p": (None, 0, 0.0),
        "epsilon_cutoff": (None, 0, 0.0),
        "eta_cutoff": (None, 0, 0.0),
        "diversity_penalty": (None, 0, 0.0),
        "penalty_alpha": (None, 0, 0.0),
        "min_length": (None, 0),
        "min_new_tokens": (None, 0),
        "forced_bos_token_id": (None,),
        "forced_eos_token_id": (None,),
        "suppress_tokens": (None, []),
        "begin_suppress_tokens": (None, []),
        "bad_words_ids": (None, []),
        "sequence_bias": (None, {}),
        "renormalize_logits": (None, False),
        "exponential_decay_length_penalty": (None,),
    }
    for key, val in raw.items():
        if key in _ALLOWED_GEN_KEYS:
            continue
        if key in _NOOP_GEN_DEFAULTS and val in _NOOP_GEN_DEFAULTS[key]:
            continue
        if val is None:
            continue
        raise ValueError(f"unsupported generation_config.{key}={val!r} in GLM-Image AR decoder")
    # Validate do_sample type if present, but keep pipeline default True (diffusers 0.42.1
    # GlmImagePipeline passes do_sample=True explicitly; callers can override via ar_do_sample).
    if "do_sample" in raw:
        require_bool(raw, "do_sample", context="generation_config")
    do_sample = PIPELINE_DEFAULT_DO_SAMPLE
    temperature = (
        require_float(raw, "temperature", context="generation_config", minimum=0.0)
        if "temperature" in raw
        else TRANSFORMERS_DEFAULT_TEMPERATURE
    )
    top_p = (
        require_float(
            raw, "top_p", context="generation_config", strictly_positive=True, maximum=1.0
        )
        if "top_p" in raw
        else TRANSFORMERS_DEFAULT_TOP_P
    )
    top_k = (
        require_int(
            raw,
            "top_k",
            context="generation_config",
            minimum=0,
            maximum=ar_config.vision_vocab_size,
        )
        if "top_k" in raw
        else min(TRANSFORMERS_DEFAULT_TOP_K, ar_config.vision_vocab_size)
    )
    eos_id = (
        require_int(
            raw,
            "eos_token_id",
            context="generation_config",
            minimum=0,
            maximum=ar_config.vision_vocab_size - 1,
        )
        if "eos_token_id" in raw
        else ar_config.eos_token_id
    )
    if eos_id != ar_config.eos_token_id:
        raise ValueError(
            f"generation_config.eos_token_id={eos_id} != text_config.eos_token_id={ar_config.eos_token_id}"
        )
    return ArGenerationDefaults(
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        eos_token_id=eos_id,
    )


def parse_byt5_config(raw: dict[str, Any]) -> ByT5Config:
    if raw.get("model_type") != "t5":
        raise ValueError(f"text_encoder.model_type must be 't5', got {raw.get('model_type')!r}")
    if raw.get("feed_forward_proj") != "gated-gelu":
        raise ValueError(
            f"text_encoder.feed_forward_proj must be 'gated-gelu', got {raw.get('feed_forward_proj')!r}"
        )
    if raw.get("dense_act_fn") != "gelu_new":
        raise ValueError(
            f"text_encoder.dense_act_fn must be 'gelu_new', got {raw.get('dense_act_fn')!r}"
        )
    if (
        "is_gated_act" in raw
        and require_bool(raw, "is_gated_act", context="text_encoder") is not True
    ):
        raise ValueError("text_encoder.is_gated_act must be true")
    vocab_size = require_int(raw, "vocab_size", context="text_encoder", minimum=259, maximum=4096)
    pad_id = require_int(
        raw, "pad_token_id", context="text_encoder", minimum=0, maximum=vocab_size - 1
    )
    eos_id = require_int(
        raw, "eos_token_id", context="text_encoder", minimum=0, maximum=vocab_size - 1
    )
    if pad_id != 0 or eos_id != 1:
        raise ValueError(
            f"ByT5 expects pad_token_id=0, eos_token_id=1, got pad={pad_id}, eos={eos_id}"
        )
    num_buckets = require_int(
        raw, "relative_attention_num_buckets", context="text_encoder", minimum=4, maximum=1024
    )
    if num_buckets % 4 != 0:
        raise ValueError(
            "relative_attention_num_buckets must be divisible by 4 for bidirectional T5"
        )
    max_distance = require_int(
        raw,
        "relative_attention_max_distance",
        context="text_encoder",
        minimum=num_buckets // 4 + 1,
        maximum=4096,
    )
    return ByT5Config(
        vocab_size=vocab_size,
        d_model=require_int(raw, "d_model", context="text_encoder", minimum=1, maximum=16384),
        d_kv=require_int(raw, "d_kv", context="text_encoder", minimum=1),
        d_ff=require_int(raw, "d_ff", context="text_encoder", minimum=1),
        num_layers=require_int(raw, "num_layers", context="text_encoder", minimum=1),
        num_heads=require_int(raw, "num_heads", context="text_encoder", minimum=1),
        relative_attention_num_buckets=num_buckets,
        relative_attention_max_distance=max_distance,
        layer_norm_epsilon=require_float(
            raw, "layer_norm_epsilon", context="text_encoder", strictly_positive=True
        ),
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )


def parse_dit_config(raw: dict[str, Any]) -> DitConfig:
    if raw.get("_class_name") != "GlmImageTransformer2DModel":
        raise ValueError(
            f"transformer._class_name must be 'GlmImageTransformer2DModel', got {raw.get('_class_name')!r}"
        )
    head_dim = require_int(raw, "attention_head_dim", context="transformer", minimum=4)
    if head_dim % 4 != 0:
        raise ValueError(
            f"transformer.attention_head_dim={head_dim} must be divisible by 4 for 2D RoPE"
        )
    time_dim = require_int(raw, "time_embed_dim", context="transformer", minimum=2)
    cond_dim = require_int(raw, "condition_dim", context="transformer", minimum=2)
    if time_dim % 2 != 0 or cond_dim % 2 != 0:
        raise ValueError("transformer.time_embed_dim and condition_dim must be even")
    return DitConfig(
        patch_size=require_int(raw, "patch_size", context="transformer", minimum=1),
        in_channels=require_int(raw, "in_channels", context="transformer", minimum=1),
        out_channels=require_int(raw, "out_channels", context="transformer", minimum=1),
        num_layers=require_int(raw, "num_layers", context="transformer", minimum=1),
        num_attention_heads=require_int(
            raw, "num_attention_heads", context="transformer", minimum=1
        ),
        attention_head_dim=head_dim,
        text_embed_dim=require_int(raw, "text_embed_dim", context="transformer", minimum=1),
        time_embed_dim=time_dim,
        condition_dim=cond_dim,
        prior_vq_quantizer_codebook_size=require_int(
            raw, "prior_vq_quantizer_codebook_size", context="transformer", minimum=1
        ),
    )


def parse_vae_config(raw: dict[str, Any]) -> VaeConfig:
    if raw.get("_class_name") != "AutoencoderKL":
        raise ValueError(f"vae._class_name must be 'AutoencoderKL', got {raw.get('_class_name')!r}")
    if raw.get("act_fn", "silu") != "silu":
        raise ValueError(f"vae.act_fn must be 'silu', got {raw.get('act_fn')!r}")
    if raw.get("use_post_quant_conv", True) is not False:
        raise ValueError("vae.use_post_quant_conv must be false")
    if raw.get("mid_block_add_attention", True) is not False:
        raise ValueError("vae.mid_block_add_attention must be false")
    block_out = require_int_list(raw, "block_out_channels", context="vae", minimum=1)
    up_types = raw.get("up_block_types")
    if (
        not isinstance(up_types, list)
        or len(up_types) != len(block_out)
        or any(t != "UpDecoderBlock2D" for t in up_types)
    ):
        raise ValueError(
            "vae.up_block_types must all be 'UpDecoderBlock2D' matching block_out_channels"
        )
    norm_groups = require_int(raw, "norm_num_groups", context="vae", minimum=1)
    for ch in block_out:
        if ch % norm_groups != 0:
            raise ValueError(
                f"vae block channel {ch} is not divisible by norm_num_groups={norm_groups}"
            )
    latent_channels = require_int(raw, "latent_channels", context="vae", minimum=1, maximum=256)
    force_upcast = (
        require_bool(raw, "force_upcast", context="vae") if "force_upcast" in raw else True
    )
    return VaeConfig(
        in_channels=require_int(raw, "in_channels", context="vae", minimum=1),
        out_channels=require_int(raw, "out_channels", context="vae", minimum=3, maximum=3),
        latent_channels=latent_channels,
        block_out_channels=block_out,
        layers_per_block=require_int(raw, "layers_per_block", context="vae", minimum=1),
        norm_num_groups=norm_groups,
        force_upcast=force_upcast,
        latents_mean=require_float_list(raw, "latents_mean", context="vae", length=latent_channels),
        latents_std=require_float_list(
            raw, "latents_std", context="vae", length=latent_channels, strictly_positive=True
        ),
    )


def parse_scheduler_config(raw: dict[str, Any]) -> SchedulerConfig:
    if raw.get("_class_name") != "FlowMatchEulerDiscreteScheduler":
        raise ValueError(
            f"scheduler._class_name must be 'FlowMatchEulerDiscreteScheduler', got {raw.get('_class_name')!r}"
        )
    for flag in (
        "invert_sigmas",
        "stochastic_sampling",
        "use_beta_sigmas",
        "use_exponential_sigmas",
        "use_karras_sigmas",
    ):
        if flag in raw and require_bool(raw, flag, context="scheduler") is not False:
            raise ValueError(f"scheduler.{flag} must be false")
    if raw.get("shift_terminal") is not None:
        raise ValueError(
            f"scheduler.shift_terminal must be null, got {raw.get('shift_terminal')!r}"
        )
    time_shift_type = require_str(raw, "time_shift_type", context="scheduler")
    if time_shift_type != "linear":
        raise ValueError(f"scheduler.time_shift_type must be 'linear', got {time_shift_type!r}")
    use_dyn = require_bool(raw, "use_dynamic_shifting", context="scheduler")
    if not use_dyn:
        raise ValueError("scheduler.use_dynamic_shifting must be true")
    base_len = require_int(
        raw, "base_image_seq_len", context="scheduler", minimum=1, maximum=1000000
    )
    max_len = require_int(
        raw, "max_image_seq_len", context="scheduler", minimum=base_len, maximum=1000000
    )
    return SchedulerConfig(
        num_train_timesteps=require_int(
            raw, "num_train_timesteps", context="scheduler", minimum=2, maximum=100000
        ),
        base_image_seq_len=base_len,
        max_image_seq_len=max_len,
        base_shift=require_float(raw, "base_shift", context="scheduler", strictly_positive=True),
        max_shift=require_float(raw, "max_shift", context="scheduler", minimum=0.0),
        shift=require_float(raw, "shift", context="scheduler", strictly_positive=True),
        use_dynamic_shifting=use_dyn,
        time_shift_type=time_shift_type,
    )


def validate_ar_tokenizer_json(raw: dict[str, Any], vocab_limit: int) -> dict[str, int]:
    """Validate processor/tokenizer.json against every contract enforced by the C++ BPE tokenizer.

    Returns a mapping of every token string (base + added) to its validated ID.
    """
    if raw.get("version") != "1.0":
        raise ValueError(f"tokenizer.json version must be '1.0', got {raw.get('version')!r}")
    if raw.get("normalizer") is not None:
        raise ValueError("GLM-Image tokenizer must not have a normalizer")
    post_proc = raw.get("post_processor")
    if post_proc is not None:
        if not isinstance(post_proc, dict):
            raise ValueError("GLM-Image tokenizer post_processor must be null or an object")
        pp_type = post_proc.get("type")
        if pp_type == "ByteLevel":
            pass
        elif pp_type == "Sequence":
            procs = post_proc.get("processors")
            if not isinstance(procs, list) or any(
                not isinstance(p, dict) or p.get("type") != "ByteLevel" for p in procs
            ):
                raise ValueError(
                    "GLM-Image tokenizer post_processor Sequence may only contain ByteLevel steps"
                )
        else:
            raise ValueError(f"unsupported GLM-Image tokenizer post_processor type {pp_type!r}")

    pre = raw.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "Sequence":
        raise ValueError("tokenizer.json pre_tokenizer must be a Sequence")
    steps = pre.get("pretokenizers")
    if not isinstance(steps, list) or len(steps) != 2:
        raise ValueError(
            "tokenizer.json pre_tokenizer must have exactly 2 steps (Split, ByteLevel)"
        )
    split_step, byte_step = steps[0], steps[1]
    if not isinstance(split_step, dict) or split_step.get("type") != "Split":
        raise ValueError("pre_tokenizer[0] must be Split")
    pattern = split_step.get("pattern")
    if not isinstance(pattern, dict) or pattern.get("Regex") != EXPECTED_SPLIT_PATTERN:
        raise ValueError("pre_tokenizer[0] Split pattern does not match GLM-Image")
    if split_step.get("behavior") != "Isolated" or split_step.get("invert") is not False:
        raise ValueError("pre_tokenizer[0] Split must be behavior='Isolated' and invert=false")
    if not isinstance(byte_step, dict) or byte_step.get("type") != "ByteLevel":
        raise ValueError("pre_tokenizer[1] must be ByteLevel")
    if byte_step.get("add_prefix_space") is not False or byte_step.get("use_regex") is not False:
        raise ValueError(
            "pre_tokenizer[1] ByteLevel must have add_prefix_space=false and use_regex=false"
        )

    model = raw.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError("tokenizer.json model must be BPE")
    if model.get("dropout") is not None or model.get("unk_token") is not None:
        raise ValueError("BPE model must have dropout=null and unk_token=null")
    if (
        model.get("continuing_subword_prefix") is not None
        or model.get("end_of_word_suffix") is not None
    ):
        raise ValueError(
            "BPE model must have continuing_subword_prefix=null and end_of_word_suffix=null"
        )
    if model.get("fuse_unk") is not False or model.get("byte_fallback") is not False:
        raise ValueError("BPE model must have fuse_unk=false and byte_fallback=false")
    if not isinstance(model.get("ignore_merges"), bool):
        raise ValueError("BPE model ignore_merges must be a boolean")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("BPE vocab must be a non-empty object")
    seen_ids: set[int] = set()
    token_to_id: dict[str, int] = {}
    for token, tid in vocab.items():
        if not isinstance(token, str) or not token:
            raise ValueError("BPE vocab contains an empty token")
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0 or tid >= vocab_limit:
            raise ValueError(f"BPE vocab id {tid!r} for {token!r} out of [0, {vocab_limit})")
        if tid in seen_ids:
            raise ValueError(f"duplicate BPE vocab id {tid}")
        seen_ids.add(tid)
        token_to_id[token] = tid

    if len(seen_ids) != len(vocab) or min(seen_ids) != 0 or max(seen_ids) != len(vocab) - 1:
        raise ValueError("BPE base vocab ids must be contiguous from 0 to len(vocab)-1")

    missing_bytes = _BYTE_LEVEL_CHARS - set(vocab.keys())
    if missing_bytes:
        raise ValueError(f"BPE vocab is missing {len(missing_bytes)} ByteLevel byte tokens")

    merges = model.get("merges")
    if not isinstance(merges, list):
        raise ValueError("BPE merges must be a list")
    saw_str = False
    saw_pair = False
    for index, merge in enumerate(merges):
        if isinstance(merge, str):
            if merge.startswith("#version"):
                continue
            saw_str = True
            parts = merge.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"invalid string BPE merge at index {index}: {merge!r}")
            left, right = parts[0], parts[1]
        elif (
            isinstance(merge, list)
            and len(merge) == 2
            and all(isinstance(p, str) and p for p in merge)
        ):
            saw_pair = True
            left, right = merge[0], merge[1]
        else:
            raise ValueError(f"invalid BPE merge entry at index {index}: {merge!r}")
        if saw_str and saw_pair:
            raise ValueError("BPE merges must not mix string and pair formats")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError(f"BPE merge ({left!r}, {right!r}) references token outside base vocab")

    added = raw.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("tokenizer.json added_tokens must be a list")
    seen_added_contents: set[str] = set()
    for index, entry in enumerate(added):
        if not isinstance(entry, dict):
            raise ValueError(f"added_tokens[{index}] must be an object")
        content = entry.get("content")
        tid = entry.get("id")
        if not isinstance(content, str) or not content:
            raise ValueError(f"added_tokens[{index}] has empty or non-string content")
        if isinstance(tid, bool) or not isinstance(tid, int) or tid < 0 or tid >= vocab_limit:
            raise ValueError(f"added_tokens[{index}] id {tid!r} out of [0, {vocab_limit})")
        if content in seen_added_contents:
            raise ValueError(f"duplicate added token content {content!r}")
        seen_added_contents.add(content)
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if entry.get(flag) is not False:
                raise ValueError(f"added_tokens[{index}] ({content!r}) must have {flag}=false")
        if not isinstance(entry.get("special"), bool):
            raise ValueError(f"added_tokens[{index}] ({content!r}) must have boolean special")
        if content in token_to_id and token_to_id[content] != tid:
            raise ValueError(
                f"added_tokens[{index}] ({content!r}) id {tid} conflicts with vocab id {token_to_id[content]}"
            )
        if tid in seen_ids and token_to_id.get(content) != tid:
            raise ValueError(f"added_tokens[{index}] ({content!r}) duplicates id {tid}")
        seen_ids.add(tid)
        token_to_id[content] = tid

    if max(seen_ids) != len(seen_ids) - 1:
        raise ValueError("combined tokenizer vocab + added_tokens ids must be contiguous from 0")

    return token_to_id


def parse_prompt_tokens_config(
    processor_dir: Path, token_to_id: dict[str, int], ar_config: ArTextConfig
) -> PromptTokensConfig:
    tc = load_json_object(processor_dir / "tokenizer_config.json")
    bos = require_str(tc, "bos_token", context="processor.tokenizer_config")
    eos = require_str(tc, "eos_token", context="processor.tokenizer_config")
    grid_bos = require_str(tc, "grid_bos_token", context="processor.tokenizer_config")
    grid_eos = require_str(tc, "grid_eos_token", context="processor.tokenizer_config")
    for label, tok in (
        ("bos_token", bos),
        ("eos_token", eos),
        ("grid_bos_token", grid_bos),
        ("grid_eos_token", grid_eos),
    ):
        if tok not in token_to_id:
            raise ValueError(
                f"processor.tokenizer_config.{label}={tok!r} is missing from tokenizer.json"
            )
    bos_id = token_to_id[bos]
    eos_id = token_to_id[eos]
    if bos_id != ar_config.image_start_token_id:
        raise ValueError(
            f"bos_token id {bos_id} != image_start_token_id {ar_config.image_start_token_id}"
        )
    if eos_id != ar_config.image_end_token_id:
        raise ValueError(
            f"eos_token id {eos_id} != image_end_token_id {ar_config.image_end_token_id}"
        )

    added_decoder = tc.get("added_tokens_decoder")
    if isinstance(added_decoder, dict):
        for raw_key, entry in added_decoder.items():
            if not _CANONICAL_UINT_RE.match(raw_key):
                raise ValueError(f"non-canonical added_tokens_decoder key {raw_key!r}")
            if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                content = entry["content"]
                if content in token_to_id and token_to_id[content] != int(raw_key):
                    raise ValueError(f"tokenizer_config id mismatch for {content!r}")

    return PromptTokensConfig(
        bos_token=bos,
        eos_token=eos,
        grid_bos_token=grid_bos,
        grid_eos_token=grid_eos,
        bos_token_id=bos_id,
        eos_token_id=eos_id,
        grid_bos_token_id=token_to_id[grid_bos],
        grid_eos_token_id=token_to_id[grid_eos],
    )


def validate_byt5_tokenizer_dir(tokenizer_dir: Path, byt5_config: ByT5Config) -> None:
    tc = load_json_object(tokenizer_dir / "tokenizer_config.json")
    if tc.get("tokenizer_class") not in (None, "ByT5Tokenizer"):
        raise ValueError(f"unsupported glyph tokenizer_class {tc.get('tokenizer_class')!r}")
    if tc.get("pad_token") not in (None, "<pad>"):
        raise ValueError(f"unexpected ByT5 pad_token {tc.get('pad_token')!r}")
    if tc.get("eos_token") not in (None, "</s>"):
        raise ValueError(f"unexpected ByT5 eos_token {tc.get('eos_token')!r}")
    if tc.get("unk_token") not in (None, "<unk>"):
        raise ValueError(f"unexpected ByT5 unk_token {tc.get('unk_token')!r}")
    expected_extra = {
        f"<extra_id_{i}>": 259 + i for i in range(max(0, byt5_config.vocab_size - 259))
    }
    expected_all = {"<pad>": 0, "</s>": 1, "<unk>": 2, **expected_extra}

    added_decoder = tc.get("added_tokens_decoder")
    if not isinstance(added_decoder, dict):
        raise ValueError("ByT5 tokenizer_config.json must declare added_tokens_decoder")
    seen_specials: set[str] = set()
    for raw_key, entry in added_decoder.items():
        if not _CANONICAL_UINT_RE.match(raw_key):
            raise ValueError(f"non-canonical ByT5 added_tokens_decoder key {raw_key!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"ByT5 added_tokens_decoder[{raw_key!r}] must be an object")
        content = entry.get("content")
        if content not in expected_all or expected_all[content] != int(raw_key):
            raise ValueError(f"unsupported ByT5 special token {content!r} -> {raw_key}")
        for flag in ("lstrip", "rstrip", "single_word"):
            if entry.get(flag) is not False:
                raise ValueError(f"unsupported ByT5 added token flag {flag} on {content!r}")
        seen_specials.add(content)
    missing_specials = set(expected_all) - seen_specials
    if missing_specials:
        raise ValueError(
            f"ByT5 added_tokens_decoder missing explicit non-stripping tokens: {sorted(missing_specials)[:5]}"
        )

    added_path = tokenizer_dir / "added_tokens.json"
    if added_path.is_file():
        added = load_json_object(added_path)
        for token, tid in added.items():
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise ValueError(f"ByT5 added token {token!r} has non-integer id {tid!r}")
            if token not in expected_all or expected_all[token] != tid:
                raise ValueError(f"unsupported ByT5 added token mapping {token!r} -> {tid}")


def resolve_geometry(
    image_height: int | None,
    image_width: int | None,
    max_sequence_length: int | None,
    *,
    vae_scale: int,
    patch_size: int,
    max_image_seq_len: int,
    ar_max_pos: int,
) -> Geometry:
    """Validate and derive all spatial and sequence bounds for a GLM-Image bundle."""
    height = DEFAULT_IMAGE_HEIGHT if image_height is None else image_height
    width = DEFAULT_IMAGE_WIDTH if image_width is None else image_width
    max_seq = DEFAULT_MAX_SEQUENCE_LENGTH if max_sequence_length is None else max_sequence_length

    if (
        isinstance(height, bool)
        or not isinstance(height, int)
        or height < 32
        or height > MAX_RUNTIME_IMAGE_DIM
    ):
        raise ValueError(
            f"image_height must be an integer in [32, {MAX_RUNTIME_IMAGE_DIM}], got {height!r}"
        )
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or width < 32
        or width > MAX_RUNTIME_IMAGE_DIM
    ):
        raise ValueError(
            f"image_width must be an integer in [32, {MAX_RUNTIME_IMAGE_DIM}], got {width!r}"
        )
    if (
        isinstance(max_seq, bool)
        or not isinstance(max_seq, int)
        or max_seq < 2
        or max_seq > MAX_RUNTIME_GLYPH_SEQ_LEN
    ):
        raise ValueError(
            f"max_sequence_length must be an integer in [2, {MAX_RUNTIME_GLYPH_SEQ_LEN}], got {max_seq!r}"
        )

    if vae_scale * patch_size != 16:
        raise ValueError(
            f"GLM-Image processor requires vae_scale * patch_size == 16 (factor 32), got {vae_scale} * {patch_size}"
        )
    factor = vae_scale * patch_size * 2
    if height % factor != 0 or width % factor != 0:
        raise ValueError(
            f"image_height ({height}) and image_width ({width}) must be divisible by {factor}"
        )

    latent_h = height // vae_scale
    latent_w = width // vae_scale
    if latent_h < 2 or latent_h > 4096 or latent_w < 2 or latent_w > 4096:
        raise ValueError(f"latent dimensions ({latent_h}x{latent_w}) must be in [2, 4096]")
    patch_h = latent_h // patch_size
    patch_w = latent_w // patch_size
    image_seq_len = patch_h * patch_w
    if image_seq_len > max_image_seq_len:
        raise ValueError(
            f"image_seq_len={image_seq_len} for {height}x{width} exceeds scheduler max_image_seq_len={max_image_seq_len}"
        )

    token_h = height // factor
    token_w = width // factor
    ratio = token_h / token_w
    prev_h = int(math.sqrt(ratio) * (factor // 2))
    prev_w = int(math.sqrt(1.0 / ratio) * (factor // 2))
    if prev_h <= 0 or prev_w <= 0 or prev_h > 256 or prev_w > 256:
        raise ValueError(
            f"aspect ratio {height}x{width} yields unsupported preview grid ({prev_h}x{prev_w})"
        )

    decode_tokens = prev_h * prev_w + token_h * token_w + 1
    max_ar_seq_len = max(max_seq, decode_tokens + 64)
    if max_ar_seq_len > ar_max_pos or max_ar_seq_len > MAX_RUNTIME_AR_SEQ_LEN:
        raise ValueError(
            f"required AR sequence length {max_ar_seq_len} exceeds limit "
            f"{min(ar_max_pos, MAX_RUNTIME_AR_SEQ_LEN)}"
        )

    return Geometry(
        image_height=height,
        image_width=width,
        latent_height=latent_h,
        latent_width=latent_w,
        patch_height=patch_h,
        patch_width=patch_w,
        token_h=token_h,
        token_w=token_w,
        prev_token_h=prev_h,
        prev_token_w=prev_w,
        max_ar_seq_len=max_ar_seq_len,
        max_glyph_seq_len=max_seq,
    )


def extract_glyph_texts(prompt: str) -> list[str]:
    """Exact match for GlmImagePipeline.get_glyph_texts on one prompt."""
    matches: list[str] = []
    for pattern in _GLYPH_PATTERNS:
        matches.extend(pattern.findall(prompt))
    return matches if matches else [""]


def compute_t2i_schedule(
    num_steps: int,
    image_seq_len: int,
    scheduler: SchedulerConfig,
) -> tuple[list[float], list[float]]:
    """Exact match for GlmImagePipeline + FlowMatchEulerDiscreteScheduler (linear time shift).

    Returns ``(timesteps, sigmas)`` where ``len(timesteps) == num_steps`` and
    ``len(sigmas) == num_steps + 1`` (terminating in 0.0).
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int):
        raise ValueError("num_steps must be an integer")
    if num_steps < 1 or num_steps >= scheduler.num_train_timesteps:
        raise ValueError(
            f"num_steps={num_steps} must be in [1, {scheduler.num_train_timesteps - 1}] "
            "to keep truncated timesteps strictly decreasing"
        )
    # Match np.linspace(num_train_timesteps, 1.0, num_steps + 1)[:-1].astype(int64).astype(float32)
    t_max = float(scheduler.num_train_timesteps)
    step = (1.0 - t_max) / float(num_steps)
    timesteps = [float(int(t_max + i * step)) for i in range(num_steps)]
    for i in range(1, num_steps):
        if timesteps[i] >= timesteps[i - 1]:
            raise ValueError(f"num_steps={num_steps} produces duplicate timestep {timesteps[i]}")

    mu = (
        math.sqrt(image_seq_len / float(scheduler.base_image_seq_len)) * scheduler.max_shift
        + scheduler.base_shift
    )
    sigmas: list[float] = []
    for t in timesteps:
        s = t / t_max
        shifted = mu / (mu + (1.0 / s - 1.0))
        sigmas.append(shifted)
    sigmas.append(0.0)
    return timesteps, sigmas
