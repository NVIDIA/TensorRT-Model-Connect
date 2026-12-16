# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration loading and validation for Irodori-TTS v5 Small."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

V5_TEXT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<whisper>",
    "</whisper>",
    "<emphasis>",
    "</emphasis>",
    "<soft>",
    "</soft>",
    "<fast>",
    "</fast>",
    "<slow>",
    "</slow>",
    "<stress>",
    "</stress>",
    "<forceful>",
    "</forceful>",
)

DEFAULT_MODERNBERT_CONFIG: dict[str, Any] = {
    "model_type": "modernbert",
    "vocab_size": 102414,
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 25,
    "num_attention_heads": 12,
    "hidden_activation": "gelu",
    "max_position_embeddings": 8192,
    "norm_eps": 1e-5,
    "norm_bias": False,
    "attention_bias": False,
    "mlp_bias": False,
    "local_attention": 128,
    "global_attn_every_n_layers": 3,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 3,
    "rope_parameters": {
        "full_attention": {"rope_type": "default", "rope_theta": 160000.0},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    },
}


@dataclass(frozen=True)
class ModernBertBackboneConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    norm_eps: float
    local_attention: int
    layer_types: tuple[str, ...]
    full_rope_theta: float
    sliding_rope_theta: float
    bos_token_id: int
    pad_token_id: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass(frozen=True)
class IrodoriModelConfig:
    flow_parameterization: str
    latent_dim: int
    model_dim: int
    num_layers: int
    num_heads: int
    mlp_ratio: float
    text_vocab_size: int
    text_special_tokens: tuple[str, ...]
    text_add_bos: bool
    pretrained_projector_hidden_ratio: float
    text_dim: int
    caption_dim: int
    speaker_dim: int
    timestep_embed_dim: int
    adaln_rank: int
    norm_eps: float
    use_duration_predictor: bool
    duration_hidden_dim: int
    duration_layers: int
    max_text_len: int
    max_voice_len: int
    max_style_len: int
    max_clip_frames: int
    min_frames: int

    @property
    def head_dim(self) -> int:
        return self.model_dim // self.num_heads

    @property
    def mlp_hidden_dim(self) -> int:
        return int(self.model_dim * self.mlp_ratio)

    @property
    def vocab_size_resolved(self) -> int:
        return self.text_vocab_size + len(self.text_special_tokens)

    @property
    def scope_pairs(self) -> tuple[tuple[int, int], ...]:
        ids = {
            token: self.text_vocab_size + idx for idx, token in enumerate(self.text_special_tokens)
        }
        pairs: list[tuple[int, int]] = []
        for token, open_id in ids.items():
            if token.startswith("<") and not token.startswith("</") and token.endswith(">"):
                close_token = "</" + token[1:]
                if close_token in ids:
                    pairs.append((open_id, ids[close_token]))
        return tuple(pairs)


@dataclass(frozen=True)
class DacvaeCodecConfig:
    codebook_dim: int
    latent_dim: int
    decoder_dim: int
    decoder_rates: tuple[int, ...]
    encoder_rates: tuple[int, ...]
    sample_rate: int

    @property
    def hop_length(self) -> int:
        hop = 1
        for rate in self.decoder_rates:
            hop *= rate
        return hop


def _loads_json_object(raw: str, label: str) -> dict[str, Any]:
    """Parse a JSON object strictly, rejecting embedded NULs and duplicate keys."""
    if "\x00" in raw:
        raise ValueError(f"{label} contains an embedded NUL byte")

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"{label} contains duplicate JSON key {key!r}")
            obj[key] = value
        return obj

    def _reject_constant(token: str) -> Any:
        raise ValueError(f"{label} contains non-standard JSON constant {token!r}")

    def _parse_finite_float(raw_num: str) -> float:
        value = float(raw_num)
        if not math.isfinite(value):
            raise ValueError(f"{label} contains out-of-range JSON float {raw_num!r}")
        return value

    def _parse_json_int(raw_num: str) -> int:
        value = int(raw_num)
        if value < -(1 << 63) or value >= (1 << 64):
            raise ValueError(f"{label} contains out-of-range JSON integer {raw_num!r}")
        return value

    def _validate_utf8_strings(root: Any) -> None:
        stack: list[Any] = [root]
        while stack:
            item = stack.pop()
            if isinstance(item, str):
                try:
                    item.encode("utf-8")
                except UnicodeEncodeError as exc:
                    raise ValueError(f"{label} contains unpaired surrogate escape") from exc
            elif isinstance(item, dict):
                for key, value in item.items():
                    stack.append(key)
                    stack.append(value)
            elif isinstance(item, list):
                stack.extend(item)

    parsed = json.loads(
        raw,
        object_pairs_hook=_no_dups,
        parse_constant=_reject_constant,
        parse_float=_parse_finite_float,
        parse_int=_parse_json_int,
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object")
    _validate_utf8_strings(parsed)
    return parsed


def _as_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise ValueError(
            f"Irodori-TTS config field {name!r} must be an integer, got {type(value).__name__}"
        )
    return value


def _as_float(value: Any, name: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(
            f"Irodori-TTS config field {name!r} must be a finite number, got {type(value).__name__}"
        )
    return float(value)


def _as_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(
            f"Irodori-TTS config field {name!r} must be a boolean, got {type(value).__name__}"
        )
    return value


def _as_str(value: Any, name: str) -> str:
    if type(value) is not str:
        raise ValueError(
            f"Irodori-TTS config field {name!r} must be a string, got {type(value).__name__}"
        )
    return value


def _as_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Irodori-TTS config field {name!r} must be a JSON object, got {value!r}")
    return value


def projector_hidden_dim(out_dim: int, ratio: float) -> int:
    """Compute PretrainedConditionProjector hidden width matching upstream rounding."""
    return max(1, int(round(out_dim * ratio)))


def _as_f32_positive(value: float, name: str) -> float:
    try:
        packed = struct.pack("<f", value)
    except OverflowError as exc:
        raise ValueError(f"Irodori-TTS {name} overflows FP32: {value!r}") from exc
    (eps32,) = struct.unpack("<f", packed)
    if not math.isfinite(eps32) or eps32 <= 0.0:
        raise ValueError(f"Irodori-TTS {name} must be positive and finite in FP32, got {value!r}")
    return eps32


_MAX_LOCAL_ATTENTION = (2**31 - 2) * 2
_MAX_ROPE_VALIDATION_POSITIONS = 8192


def _validate_rope_theta(theta: float, head_dim: int, max_positions: int, label: str) -> None:
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"Irodori-TTS ModernBERT {label} must be finite and positive")
    for idx in range(0, head_dim, 2):
        exp = idx / head_dim
        try:
            denom = theta**exp
            inv_freq = 1.0 / denom
            max_angle = (max_positions - 1) * inv_freq
        except (OverflowError, ZeroDivisionError) as exc:
            raise ValueError(
                f"Irodori-TTS ModernBERT {label} produces non-finite RoPE frequencies"
            ) from exc
        if (
            denom == 0.0
            or not math.isfinite(denom)
            or not math.isfinite(inv_freq)
            or not math.isfinite(max_angle)
            or not math.isfinite(math.cos(max_angle))
            or not math.isfinite(math.sin(max_angle))
        ):
            raise ValueError(f"Irodori-TTS ModernBERT {label} produces non-finite RoPE frequencies")


def _validate_rope_obj(obj: dict[str, Any], label: str, allowed_keys: frozenset[str]) -> None:
    extra = set(obj) - allowed_keys
    if extra:
        raise ValueError(f"Irodori-TTS ModernBERT {label} has unsupported keys: {sorted(extra)}")
    if "rope_type" in obj and obj["rope_type"] is not None:
        rope_type = _as_str(obj["rope_type"], f"{label}.rope_type").strip().lower()
        if rope_type != "default":
            raise ValueError(
                f"Irodori-TTS ModernBERT only supports rope_type='default', got {rope_type!r}"
            )


def _req(raw: dict[str, Any], key: str) -> Any:
    if key not in raw:
        raise KeyError(f"Missing required Irodori-TTS config field: {key!r}")
    return raw[key]


def _opt_int(raw: dict[str, Any], key: str, default: int) -> int:
    return default if key not in raw else _as_int(raw[key], key)


def _opt_float(raw: dict[str, Any], key: str, default: float) -> float:
    return default if key not in raw else _as_float(raw[key], key)


def _opt_bool(raw: dict[str, Any], key: str, default: bool) -> bool:
    return default if key not in raw else _as_bool(raw[key], key)


def _opt_str(raw: dict[str, Any], key: str, default: str) -> str:
    return default if key not in raw else _as_str(raw[key], key)


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read and strictly parse the JSON header of a safetensors file."""
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Irodori-TTS checkpoint is truncated: {path}")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > 64 * 1024 * 1024:
            raise ValueError(f"Irodori-TTS checkpoint has an invalid safetensors header: {path}")
        raw_bytes = handle.read(header_len)
        if len(raw_bytes) != header_len:
            raise ValueError(f"Irodori-TTS checkpoint header is truncated: {path}")
    return _loads_json_object(raw_bytes.decode("utf-8"), f"safetensors header ({path.name})")


def read_safetensors_metadata(path: Path) -> dict[str, str]:
    """Read only the JSON header metadata of a safetensors file."""
    header = read_safetensors_header(path)
    meta = header.get("__metadata__", {})
    if not isinstance(meta, dict):
        raise ValueError("Irodori-TTS checkpoint safetensors metadata must be a JSON object")
    out: dict[str, str] = {}
    for k, v in meta.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError("Irodori-TTS checkpoint safetensors metadata entries must be strings")
        out[k] = v
    return out


def parse_modernbert_config(raw: dict[str, Any]) -> ModernBertBackboneConfig:
    raw = _as_dict(raw, "text_encoder_config")
    model_type = _opt_str(raw, "model_type", "").lower()
    if model_type != "modernbert":
        raise ValueError(
            f"Irodori-TTS requires a ModernBERT text backbone, got {raw.get('model_type')!r}"
        )
    if (
        _opt_bool(raw, "norm_bias", False)
        or _opt_bool(raw, "attention_bias", False)
        or _opt_bool(raw, "mlp_bias", False)
    ):
        raise ValueError(
            "Irodori-TTS ModernBERT backbone does not support norm/attention/mlp biases"
        )
    activation = _opt_str(raw, "hidden_activation", "gelu").lower()
    if activation != "gelu":
        raise ValueError(
            f"Irodori-TTS ModernBERT backbone requires gelu activation, got {activation!r}"
        )

    num_layers = _as_int(_req(raw, "num_hidden_layers"), "num_hidden_layers")
    hidden_size = _as_int(_req(raw, "hidden_size"), "hidden_size")
    num_heads = _as_int(_req(raw, "num_attention_heads"), "num_attention_heads")
    intermediate_size = _as_int(_req(raw, "intermediate_size"), "intermediate_size")
    vocab_size = _as_int(_req(raw, "vocab_size"), "vocab_size")
    if num_layers < 1 or hidden_size < 1 or num_heads < 1 or hidden_size % num_heads != 0:
        raise ValueError(
            "Irodori-TTS ModernBERT hidden_size must be divisible by num_attention_heads"
        )
    if intermediate_size < 1 or vocab_size < 1:
        raise ValueError("Irodori-TTS ModernBERT intermediate_size and vocab_size must be positive")
    if num_layers > 256:
        raise ValueError(
            f"Irodori-TTS ModernBERT num_hidden_layers={num_layers} exceeds limit of 256"
        )
    if (hidden_size // num_heads) % 2 != 0:
        raise ValueError("Irodori-TTS ModernBERT head_dim must be even for RoPE")

    if "layer_types" in raw:
        raw_layer_types = raw["layer_types"]
        if (
            not isinstance(raw_layer_types, list)
            or len(raw_layer_types) != num_layers
            or any(type(item) is not str for item in raw_layer_types)
        ):
            raise ValueError(
                f"Irodori-TTS ModernBERT layer_types must be a list of {num_layers} strings"
            )
        layer_types = tuple(raw_layer_types)
    else:
        every = _opt_int(raw, "global_attn_every_n_layers", 3)
        if every < 1:
            raise ValueError("global_attn_every_n_layers must be positive")
        layer_types = tuple(
            "full_attention" if idx % every == 0 else "sliding_attention"
            for idx in range(num_layers)
        )
    valid_types = {"full_attention", "global_attention", "sliding_attention", "local_attention"}
    if any(lt not in valid_types for lt in layer_types):
        raise ValueError(f"Irodori-TTS ModernBERT has unsupported layer_types: {layer_types}")

    if "rope_scaling" in raw and raw["rope_scaling"] is not None:
        rope_scaling = _as_dict(raw["rope_scaling"], "rope_scaling")
        _validate_rope_obj(rope_scaling, "rope_scaling", frozenset({"rope_type", "type"}))
        if "type" in rope_scaling and rope_scaling["type"] is not None:
            rt = _as_str(rope_scaling["type"], "rope_scaling.type").strip().lower()
            if rt != "default":
                raise ValueError(
                    f"Irodori-TTS ModernBERT only supports default RoPE scaling, got {rt!r}"
                )

    rope_params = (
        _as_dict(raw["rope_parameters"], "rope_parameters") if "rope_parameters" in raw else {}
    )
    _validate_rope_obj(
        rope_params,
        "rope_parameters",
        frozenset({"full_attention", "sliding_attention", "rope_type", "rope_theta"}),
    )
    flat_theta = (
        _as_float(rope_params["rope_theta"], "rope_parameters.rope_theta")
        if "rope_theta" in rope_params
        else None
    )
    full_rope_obj = (
        _as_dict(rope_params["full_attention"], "rope_parameters.full_attention")
        if "full_attention" in rope_params
        else {}
    )
    _validate_rope_obj(
        full_rope_obj,
        "rope_parameters.full_attention",
        frozenset({"rope_type", "rope_theta"}),
    )
    sliding_rope_obj = (
        _as_dict(rope_params["sliding_attention"], "rope_parameters.sliding_attention")
        if "sliding_attention" in rope_params
        else {}
    )
    _validate_rope_obj(
        sliding_rope_obj,
        "rope_parameters.sliding_attention",
        frozenset({"rope_type", "rope_theta"}),
    )
    if "rope_theta" in full_rope_obj:
        full_theta = _as_float(
            full_rope_obj["rope_theta"], "rope_parameters.full_attention.rope_theta"
        )
    elif flat_theta is not None:
        full_theta = flat_theta
    else:
        full_theta = _opt_float(raw, "global_rope_theta", 160000.0)
    if "rope_theta" in sliding_rope_obj:
        sliding_theta = _as_float(
            sliding_rope_obj["rope_theta"], "rope_parameters.sliding_attention.rope_theta"
        )
    elif flat_theta is not None:
        sliding_theta = flat_theta
    else:
        sliding_theta = _opt_float(raw, "local_rope_theta", 10000.0)
    head_dim = hidden_size // num_heads
    _validate_rope_theta(full_theta, head_dim, _MAX_ROPE_VALIDATION_POSITIONS, "full_rope_theta")
    _validate_rope_theta(
        sliding_theta, head_dim, _MAX_ROPE_VALIDATION_POSITIONS, "sliding_rope_theta"
    )

    local_attention = _opt_int(raw, "local_attention", 128)
    if local_attention < 2 or local_attention % 2 != 0 or local_attention > _MAX_LOCAL_ATTENTION:
        raise ValueError(
            "Irodori-TTS ModernBERT local_attention must be an even integer in "
            f"[2, {_MAX_LOCAL_ATTENTION}], got {local_attention}"
        )

    if "norm_eps" in raw:
        norm_eps = _as_float(raw["norm_eps"], "norm_eps")
    elif "layer_norm_eps" in raw:
        norm_eps = _as_float(raw["layer_norm_eps"], "layer_norm_eps")
    else:
        norm_eps = 1e-5
    norm_eps = _as_f32_positive(norm_eps, "ModernBERT norm_eps")

    bos_token_id = _opt_int(raw, "bos_token_id", 1)
    pad_token_id = _opt_int(raw, "pad_token_id", 3)
    if not (0 <= bos_token_id < vocab_size) or not (0 <= pad_token_id < vocab_size):
        raise ValueError(
            "Irodori-TTS ModernBERT bos_token_id and pad_token_id must be in [0, vocab_size)"
        )

    return ModernBertBackboneConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        norm_eps=norm_eps,
        local_attention=local_attention,
        layer_types=layer_types,
        full_rope_theta=full_theta,
        sliding_rope_theta=sliding_theta,
        bos_token_id=bos_token_id,
        pad_token_id=pad_token_id,
    )


def parse_irodori_config(raw: dict[str, Any]) -> IrodoriModelConfig:
    raw = _as_dict(raw, "config_json")
    flow_param = _opt_str(raw, "flow_parameterization", "rf_velocity").strip().lower()
    if flow_param != "rf_velocity":
        raise ValueError(f"Irodori-TTS family supports rf_velocity only, got {flow_param!r}")
    if not _opt_bool(raw, "use_duration_predictor", False):
        raise ValueError("Irodori-TTS family requires use_duration_predictor=true")

    model_dim = _as_int(_req(raw, "model_dim"), "model_dim")
    num_heads = _as_int(_req(raw, "num_heads"), "num_heads")
    num_layers = _as_int(_req(raw, "num_layers"), "num_layers")
    latent_dim = _as_int(_req(raw, "latent_dim"), "latent_dim")
    if model_dim < 1 or num_heads < 2 or num_heads % 2 != 0 or model_dim % num_heads != 0:
        raise ValueError("Irodori-TTS requires even num_heads >= 2 dividing model_dim")
    if (model_dim // num_heads) % 2 != 0:
        raise ValueError("Irodori-TTS head_dim must be even for half-RoPE")
    if num_layers < 1 or latent_dim < 1:
        raise ValueError("Irodori-TTS num_layers and latent_dim must be positive")

    timestep_embed_dim = _opt_int(raw, "timestep_embed_dim", 512)
    if timestep_embed_dim < 2 or timestep_embed_dim % 2 != 0:
        raise ValueError("Irodori-TTS timestep_embed_dim must be positive and even")

    if "text_special_tokens" in raw:
        raw_special = raw["text_special_tokens"]
        if not isinstance(raw_special, list):
            raise ValueError("Irodori-TTS text_special_tokens must be a list of strings")
        special_tokens = tuple(raw_special)
    else:
        special_tokens = V5_TEXT_SPECIAL_TOKENS
    if len(set(special_tokens)) != len(special_tokens) or any(
        type(t) is not str or not t for t in special_tokens
    ):
        raise ValueError("Irodori-TTS text_special_tokens must be unique non-empty strings")

    sampling = _as_dict(raw["sampling"], "sampling") if "sampling" in raw else {}
    mlp_ratio = _opt_float(raw, "mlp_ratio", 2.875)
    proj_ratio = _opt_float(raw, "pretrained_projector_hidden_ratio", 2.0)
    text_vocab_size = _opt_int(raw, "text_vocab_size", 102400)
    text_dim = _opt_int(raw, "text_dim", 512)
    caption_dim = _opt_int(raw, "caption_dim", 512)
    speaker_dim = _opt_int(raw, "speaker_dim", 768)
    raw_adaln_rank = _opt_int(raw, "adaln_rank", 192)
    norm_eps = _opt_float(raw, "norm_eps", 1e-5)
    duration_hidden_dim = _opt_int(raw, "duration_hidden_dim", 1024)
    duration_layers = _opt_int(raw, "duration_layers", 3)
    max_text_len = _opt_int(raw, "max_text_len", 1024)
    max_voice_len = _opt_int(raw, "max_voice_len", 256)
    max_style_len = _opt_int(raw, "max_style_len", 256)
    max_clip_frames = _opt_int(sampling, "max_clip_frames", 1500)
    min_frames = _opt_int(sampling, "min_frames", 25)

    if mlp_ratio <= 0.0 or int(model_dim * mlp_ratio) < 1:
        raise ValueError("Irodori-TTS mlp_ratio must yield a positive MLP hidden size")
    if (
        proj_ratio <= 0.0
        or projector_hidden_dim(text_dim, proj_ratio) < 1
        or projector_hidden_dim(caption_dim, proj_ratio) < 1
    ):
        raise ValueError("Irodori-TTS pretrained_projector_hidden_ratio must be positive")
    if text_vocab_size < 1 or text_dim < 1 or caption_dim < 1 or speaker_dim < 1:
        raise ValueError("Irodori-TTS vocab and feature dimensions must be positive")
    if raw_adaln_rank < 1:
        raise ValueError("Irodori-TTS adaln_rank must be positive")
    norm_eps = _as_f32_positive(norm_eps, "norm_eps")
    if num_layers > 256:
        raise ValueError(f"Irodori-TTS num_layers={num_layers} exceeds limit of 256")
    if duration_hidden_dim < 1 or duration_layers < 1 or duration_layers > 64:
        raise ValueError(
            "Irodori-TTS duration_hidden_dim must be positive and duration_layers in [1, 64]"
        )
    if max_text_len < 16 or max_voice_len < 1 or max_style_len < 1:
        raise ValueError("Irodori-TTS max_text_len (>= 16) and caption lengths (>= 1) are invalid")
    if min_frames < 1 or max_clip_frames < min_frames:
        raise ValueError("Irodori-TTS requires 1 <= min_frames <= max_clip_frames")

    cfg = IrodoriModelConfig(
        flow_parameterization=flow_param,
        latent_dim=latent_dim,
        model_dim=model_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        text_vocab_size=text_vocab_size,
        text_special_tokens=special_tokens,
        text_add_bos=_opt_bool(raw, "text_add_bos", True),
        pretrained_projector_hidden_ratio=proj_ratio,
        text_dim=text_dim,
        caption_dim=caption_dim,
        speaker_dim=speaker_dim,
        timestep_embed_dim=timestep_embed_dim,
        adaln_rank=min(raw_adaln_rank, model_dim),
        norm_eps=norm_eps,
        use_duration_predictor=True,
        duration_hidden_dim=duration_hidden_dim,
        duration_layers=duration_layers,
        max_text_len=max_text_len,
        max_voice_len=max_voice_len,
        max_style_len=max_style_len,
        max_clip_frames=max_clip_frames,
        min_frames=min_frames,
    )
    if not cfg.scope_pairs:
        raise ValueError("Irodori-TTS Duration Predictor requires <name>/</name> scope tag pairs")
    if len(cfg.scope_pairs) > 64:
        raise ValueError(
            f"Irodori-TTS Duration Predictor supports at most 64 scope pairs, got {len(cfg.scope_pairs)}"
        )
    return cfg


def parse_dacvae_config(raw: dict[str, Any]) -> DacvaeCodecConfig:
    raw = _as_dict(raw, "dacvae_metadata")
    kwargs = _as_dict(raw["kwargs"], "dacvae_metadata.kwargs") if "kwargs" in raw else raw
    raw_dec_rates = _req(kwargs, "decoder_rates")
    if not isinstance(raw_dec_rates, list) or not raw_dec_rates:
        raise ValueError("Irodori-TTS DACVAE decoder_rates must be a non-empty list of integers")
    decoder_rates = tuple(_as_int(r, "decoder_rates[]") for r in raw_dec_rates)
    if any(r < 2 or r % 2 != 0 for r in decoder_rates):
        raise ValueError(
            f"Irodori-TTS DACVAE requires even decoder_rates >= 2, got {decoder_rates}"
        )
    if "encoder_rates" in kwargs:
        raw_enc_rates = kwargs["encoder_rates"]
        if not isinstance(raw_enc_rates, list) or not raw_enc_rates:
            raise ValueError(
                "Irodori-TTS DACVAE encoder_rates must be a non-empty list of integers"
            )
        encoder_rates = tuple(_as_int(r, "encoder_rates[]") for r in raw_enc_rates)
    else:
        encoder_rates = tuple(reversed(decoder_rates))

    codebook_dim = _as_int(_req(kwargs, "codebook_dim"), "codebook_dim")
    latent_dim = _as_int(_req(kwargs, "latent_dim"), "latent_dim")
    decoder_dim = _as_int(_req(kwargs, "decoder_dim"), "decoder_dim")
    sample_rate = _as_int(_req(kwargs, "sample_rate"), "sample_rate")
    if codebook_dim < 1 or latent_dim < 1 or decoder_dim < 1:
        raise ValueError(
            "Irodori-TTS DACVAE codebook_dim, latent_dim, and decoder_dim must be positive"
        )
    if decoder_dim % (2 ** len(decoder_rates)) != 0:
        raise ValueError("Irodori-TTS DACVAE decoder_dim must divide cleanly across decoder stages")
    if not 8000 <= sample_rate <= 192000:
        raise ValueError(
            f"Irodori-TTS DACVAE sample_rate must be in [8000, 192000], got {sample_rate}"
        )
    return DacvaeCodecConfig(
        codebook_dim=codebook_dim,
        latent_dim=latent_dim,
        decoder_dim=decoder_dim,
        decoder_rates=decoder_rates,
        encoder_rates=encoder_rates,
        sample_rate=sample_rate,
    )


def load_checkpoint_configs(model_dir: Path) -> tuple[IrodoriModelConfig, ModernBertBackboneConfig]:
    """Load Irodori-TTS and embedded ModernBERT configs from ``model.safetensors`` metadata."""
    ckpt = model_dir / "model.safetensors"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Irodori-TTS checkpoint not found: {ckpt}")
    meta = read_safetensors_metadata(ckpt)
    if "config_json" not in meta:
        raise ValueError("Irodori-TTS checkpoint metadata is missing 'config_json'")
    model_cfg = parse_irodori_config(_loads_json_object(meta["config_json"], "config_json"))
    raw_backbone = (
        _loads_json_object(meta["text_encoder_config_json"], "text_encoder_config_json")
        if "text_encoder_config_json" in meta
        else dict(DEFAULT_MODERNBERT_CONFIG)
    )
    backbone_cfg = parse_modernbert_config(raw_backbone)
    if backbone_cfg.vocab_size != model_cfg.vocab_size_resolved:
        raise ValueError(
            f"ModernBERT vocab_size ({backbone_cfg.vocab_size}) does not match "
            f"Irodori-TTS resolved vocab ({model_cfg.vocab_size_resolved})"
        )
    return model_cfg, backbone_cfg
