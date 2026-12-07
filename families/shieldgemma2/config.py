# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration validation for ShieldGemma 2 checkpoints."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RESAMPLE_BILINEAR = 2
VOCABULARY_ID = "shieldgemma2:policies"
SUPPORTED_PRECISIONS = frozenset({"bf16", "fp32"})
_INT32_MAX = (1 << 31) - 1
_MAX_IMAGE_DIM = 32768
_MAX_INPUT_PIXELS = 64_000_000


def compute_rope_tables(
    theta: float,
    head_dim: int,
    max_positions: int,
    *,
    linear_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 RoPE cos/sin tables [max_positions, head_dim] matching Gemma3RotaryEmbedding."""
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"RoPE head_dim must be positive and even, got {head_dim}")
    if max_positions <= 0:
        raise ValueError(f"RoPE max_positions must be positive, got {max_positions}")
    if not math.isfinite(theta) or theta <= 0.0:
        raise ValueError(f"RoPE theta must be finite and positive, got {theta}")
    if not math.isfinite(linear_factor) or linear_factor < 1.0:
        raise ValueError(f"RoPE linear_factor must be finite and >= 1.0, got {linear_factor}")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        factor_f32 = np.float32(linear_factor)
        if not math.isfinite(float(factor_f32)) or float(factor_f32) < 1.0:
            raise ValueError(f"RoPE linear_factor overflows float32: {linear_factor}")
        exponents = np.arange(0, head_dim, 2, dtype=np.int64).astype(np.float32) / np.float32(head_dim)
        powers = (np.float64(theta) ** exponents.astype(np.float64)).astype(np.float32)
        if not (np.isfinite(powers).all() and (powers > 0.0).all()):
            raise ValueError(f"RoPE base powers overflow or underflow float32 for theta={theta}")
        inv_freq = (np.float32(1.0) / powers).astype(np.float32)
        if linear_factor != 1.0:
            inv_freq = (inv_freq / factor_f32).astype(np.float32)
        if not (np.isfinite(inv_freq).all() and (inv_freq > 0.0).all()):
            raise ValueError(
                f"RoPE inverse frequencies overflow or underflow float32 (theta={theta}, factor={linear_factor})"
            )
        positions = np.arange(max_positions, dtype=np.float32)[:, None]
        freqs = positions * inv_freq[None, :]
        if not np.isfinite(freqs).all():
            raise ValueError("Computed nonfinite RoPE frequencies")
    angles = np.concatenate([freqs, freqs], axis=1).astype(np.float64)
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    if not (np.isfinite(cos).all() and np.isfinite(sin).all()):
        raise ValueError("Computed nonfinite RoPE table values")
    return cos, sin


def _unique_object(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON configuration key: {key}")
        result[key] = value
    return result


def read_json_object(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"Required ShieldGemma 2 file is missing: {path.name}")
    parsed = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(parsed, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return parsed


def _require_int(
    obj: dict[str, object],
    key: str,
    *,
    minimum: int | None = None,
    maximum: int | None = _INT32_MAX,
) -> int:
    if key not in obj:
        raise ValueError(f"Missing required ShieldGemma 2 config integer: {key}")
    value = obj[key]
    if type(value) is not int:
        raise ValueError(f"ShieldGemma 2 config {key} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"ShieldGemma 2 config {key} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"ShieldGemma 2 config {key} must be <= {maximum}, got {value}")
    return value


def _optional_int(
    obj: dict[str, object],
    key: str,
    default: int,
    *,
    minimum: int | None = None,
    maximum: int | None = _INT32_MAX,
) -> int:
    if key not in obj:
        value = default
    else:
        value = obj[key]
        if type(value) is not int:
            raise ValueError(f"ShieldGemma 2 config {key} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"ShieldGemma 2 config {key} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"ShieldGemma 2 config {key} must be <= {maximum}, got {value}")
    return value


def _to_finite_float(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"ShieldGemma 2 {label} must be a number, got {value!r}")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"ShieldGemma 2 {label} overflows float range") from exc
    if not math.isfinite(result):
        raise ValueError(f"ShieldGemma 2 {label} must be finite, got {value!r}")
    return result


def _require_float(obj: dict[str, object], key: str, *, positive: bool = False) -> float:
    if key not in obj:
        raise ValueError(f"Missing required ShieldGemma 2 config number: {key}")
    result = _to_finite_float(obj[key], f"config {key}")
    if positive and result <= 0.0:
        raise ValueError(f"ShieldGemma 2 config {key} must be positive, got {obj[key]!r}")
    return result


def _require_fp32_positive_float(obj: dict[str, object], key: str) -> float:
    val = _require_float(obj, key, positive=True)
    with np.errstate(over="ignore", under="ignore"):
        val_f32 = float(np.float32(val))
    if not math.isfinite(val_f32) or val_f32 <= 0.0:
        raise ValueError(f"ShieldGemma 2 config {key} must be finite and positive in float32, got {val!r}")
    return val_f32


def _optional_positive_float(obj: dict[str, object], key: str) -> float | None:
    if key not in obj or obj[key] is None:
        return None
    return _require_fp32_positive_float(obj, key)


def _require_bool(obj: dict[str, object], key: str, expected: bool | None = None) -> bool:
    if key not in obj:
        raise ValueError(f"Missing required ShieldGemma 2 config boolean: {key}")
    value = obj[key]
    if type(value) is not bool:
        raise ValueError(f"ShieldGemma 2 config {key} must be a boolean, got {value!r}")
    if expected is not None and value is not expected:
        raise ValueError(f"Unsupported ShieldGemma 2 config {key}: {value!r}")
    return value


def _require_str(obj: dict[str, object], key: str, expected: str | None = None) -> str:
    if key not in obj:
        raise ValueError(f"Missing required ShieldGemma 2 config string: {key}")
    value = obj[key]
    if type(value) is not str or not value:
        raise ValueError(f"ShieldGemma 2 config {key} must be a nonempty string, got {value!r}")
    if expected is not None and value != expected:
        raise ValueError(f"Unsupported ShieldGemma 2 config {key}: {value!r}")
    return value


def _require_triple(
    obj: dict[str, object], key: str, *, min_value: float | None = None, positive: bool = False
) -> tuple[float, float, float]:
    if key not in obj:
        raise ValueError(f"Missing required ShieldGemma 2 processor list: {key}")
    value = obj[key]
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"ShieldGemma 2 processor {key} must be a 3-element list")
    out: list[float] = []
    for item in value:
        num = _to_finite_float(item, f"processor {key}")
        if positive and num <= 0.0:
            raise ValueError(f"ShieldGemma 2 processor {key} entries must be positive")
        if min_value is not None and num < min_value:
            raise ValueError(f"ShieldGemma 2 processor {key} entries must be >= {min_value}")
        out.append(num)
    return (out[0], out[1], out[2])


def _extract_special_token(obj: dict[str, object], key: str) -> str:
    if key not in obj:
        raise ValueError(f"Missing special token in special_tokens_map.json: {key}")
    raw = obj[key]
    if isinstance(raw, str) and raw:
        return raw
    if isinstance(raw, dict):
        content = raw.get("content")
        if isinstance(content, str) and content:
            return content
    raise ValueError(f"Invalid special token definition for {key}")


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_channels: int
    image_size: int
    patch_size: int
    layer_norm_eps: float

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass(frozen=True)
class TextConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    query_pre_attn_scalar: float
    sliding_window: int
    sliding_window_pattern: int
    layer_types: tuple[str, ...]
    rope_theta: float
    rope_local_base_freq: float
    rope_linear_factor: float
    attn_logit_softcapping: float | None
    final_logit_softcapping: float | None

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


@dataclass(frozen=True)
class PreprocessConfig:
    image_height: int
    image_width: int
    resample: int
    rescale_factor: float
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]


@dataclass(frozen=True)
class PolicyDefinition:
    name: str
    description: str


@dataclass(frozen=True)
class SpecialTokens:
    bos_token: str
    boi_token: str
    eoi_token: str
    image_token: str


@dataclass(frozen=True)
class ModelConfig:
    vision: VisionConfig
    text: TextConfig
    preprocess: PreprocessConfig
    policies: tuple[PolicyDefinition, ...]
    special_tokens: SpecialTokens
    chat_template: str
    mm_tokens_per_image: int
    boi_token_index: int
    eoi_token_index: int
    image_token_index: int
    yes_token_index: int
    no_token_index: int

    @property
    def projector_tokens_per_side(self) -> int:
        return math.isqrt(self.mm_tokens_per_image)

    @property
    def projector_kernel_size(self) -> int:
        return self.vision.grid_size // self.projector_tokens_per_side


def _parse_vision(raw: object) -> VisionConfig:
    if not isinstance(raw, dict):
        raise ValueError("ShieldGemma 2 config vision_config must be an object")
    _require_str(raw, "model_type", "siglip_vision_model")
    _require_str(raw, "hidden_act", "gelu_pytorch_tanh")
    if "vision_use_head" in raw:
        _require_bool(raw, "vision_use_head", False)
    num_channels = _optional_int(raw, "num_channels", 3, minimum=1)
    if num_channels != 3:
        raise ValueError(f"ShieldGemma 2 vision num_channels must be 3, got {num_channels}")
    hidden_size = _require_int(raw, "hidden_size", minimum=1)
    intermediate_size = _require_int(raw, "intermediate_size", minimum=1)
    num_hidden_layers = _require_int(raw, "num_hidden_layers", minimum=1)
    num_attention_heads = _require_int(raw, "num_attention_heads", minimum=1)
    image_size = _require_int(raw, "image_size", minimum=1, maximum=_MAX_IMAGE_DIM)
    patch_size = _require_int(raw, "patch_size", minimum=1, maximum=_MAX_IMAGE_DIM)
    if image_size * image_size > _MAX_INPUT_PIXELS:
        raise ValueError(f"ShieldGemma 2 vision image_size {image_size} exceeds pixel budget {_MAX_INPUT_PIXELS}")
    layer_norm_eps = _require_fp32_positive_float(raw, "layer_norm_eps")
    if hidden_size % num_attention_heads != 0:
        raise ValueError("ShieldGemma 2 vision hidden_size must be divisible by num_attention_heads")
    if image_size % patch_size != 0:
        raise ValueError("ShieldGemma 2 vision image_size must be divisible by patch_size")
    return VisionConfig(
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_channels=num_channels,
        image_size=image_size,
        patch_size=patch_size,
        layer_norm_eps=layer_norm_eps,
    )


def _parse_rope_config(raw: dict[str, object]) -> tuple[float, float, float]:
    """Resolve (full_theta, sliding_theta, full_linear_factor) matching Transformers 5.2.0 Gemma3."""
    full_cfg: dict[str, object] = {"rope_type": "default"}
    slide_cfg: dict[str, object] = {"rope_type": "default"}

    rope_params = raw.get("rope_parameters")
    if rope_params is not None:
        if not isinstance(rope_params, dict):
            raise ValueError("ShieldGemma 2 text rope_parameters must be an object or null")
        unknown_layers = set(rope_params) - {"full_attention", "sliding_attention"}
        if unknown_layers:
            raise ValueError(f"Unsupported ShieldGemma 2 rope_parameters keys: {sorted(unknown_layers)}")
        if rope_params.get("full_attention") is not None:
            if not isinstance(rope_params["full_attention"], dict):
                raise ValueError("ShieldGemma 2 rope_parameters.full_attention must be an object")
            full_cfg = dict(rope_params["full_attention"])
        if rope_params.get("sliding_attention") is not None:
            if not isinstance(rope_params["sliding_attention"], dict):
                raise ValueError("ShieldGemma 2 rope_parameters.sliding_attention must be an object")
            slide_cfg = dict(rope_params["sliding_attention"])

    rope_scaling = raw.get("rope_scaling")
    if rope_scaling is not None:
        if not isinstance(rope_scaling, dict):
            raise ValueError("ShieldGemma 2 text rope_scaling must be an object or null")
        # Matches Gemma3TextConfig.convert_rope_params_to_dict: legacy rope_scaling updates full_attention last.
        full_cfg.update(rope_scaling)

    if "rope_theta" not in full_cfg:
        full_cfg["rope_theta"] = (
            _require_float(raw, "rope_theta", positive=True) if "rope_theta" in raw else 1_000_000.0
        )
    if "rope_theta" not in slide_cfg:
        slide_cfg["rope_theta"] = (
            _require_float(raw, "rope_local_base_freq", positive=True)
            if "rope_local_base_freq" in raw
            else 10_000.0
        )

    unknown_full = set(full_cfg) - {"rope_type", "rope_theta", "factor"}
    if unknown_full:
        raise ValueError(f"Unsupported full_attention rope_parameters keys: {sorted(unknown_full)}")
    rope_theta = _require_float(full_cfg, "rope_theta", positive=True)
    full_type = _require_str(full_cfg, "rope_type") if "rope_type" in full_cfg else "default"
    if full_type == "default":
        if "factor" in full_cfg:
            raise ValueError("ShieldGemma 2 default full_attention RoPE does not accept factor")
        linear_factor = 1.0
    elif full_type == "linear":
        linear_factor = _require_float(full_cfg, "factor", positive=True)
        if linear_factor < 1.0:
            raise ValueError(
                f"ShieldGemma 2 linear full_attention factor must be >= 1.0, got {linear_factor}"
            )
    else:
        raise ValueError(f"Unsupported ShieldGemma 2 full_attention rope_type: {full_type!r}")

    unknown_slide = set(slide_cfg) - {"rope_type", "rope_theta"}
    if unknown_slide:
        raise ValueError(f"Unsupported sliding_attention rope_parameters keys: {sorted(unknown_slide)}")
    sliding_theta = _require_float(slide_cfg, "rope_theta", positive=True)
    if "rope_type" in slide_cfg:
        _require_str(slide_cfg, "rope_type", "default")

    return rope_theta, sliding_theta, linear_factor


def _parse_layer_types(
    raw: dict[str, object], num_hidden_layers: int, sliding_window_pattern: int
) -> tuple[str, ...]:
    explicit = raw.get("layer_types")
    if explicit is None:
        return tuple(
            "sliding_attention" if (i + 1) % sliding_window_pattern else "full_attention"
            for i in range(num_hidden_layers)
        )
    if not isinstance(explicit, list) or len(explicit) != num_hidden_layers:
        raise ValueError("ShieldGemma 2 layer_types length must match num_hidden_layers")
    valid = {"sliding_attention", "full_attention"}
    result = []
    for item in explicit:
        if type(item) is not str or item not in valid:
            raise ValueError(f"Unsupported ShieldGemma 2 layer_type: {item!r}")
        result.append(item)
    return tuple(result)


def _parse_text(raw: object) -> TextConfig:
    if not isinstance(raw, dict):
        raise ValueError("ShieldGemma 2 config text_config must be an object")
    _require_str(raw, "model_type", "gemma3_text")
    _require_str(raw, "hidden_activation", "gelu_pytorch_tanh")
    if "attention_bias" in raw:
        _require_bool(raw, "attention_bias", False)
    if "use_bidirectional_attention" in raw:
        _require_bool(raw, "use_bidirectional_attention", False)
    if "tie_word_embeddings" in raw:
        _require_bool(raw, "tie_word_embeddings", True)
    vocab_size = _require_int(raw, "vocab_size", minimum=2)
    hidden_size = _require_int(raw, "hidden_size", minimum=1)
    intermediate_size = _require_int(raw, "intermediate_size", minimum=1)
    num_hidden_layers = _require_int(raw, "num_hidden_layers", minimum=1)
    num_attention_heads = _require_int(raw, "num_attention_heads", minimum=1)
    num_key_value_heads = _require_int(raw, "num_key_value_heads", minimum=1)
    head_dim = _require_int(raw, "head_dim", minimum=2)
    max_position_embeddings = _require_int(raw, "max_position_embeddings", minimum=1)
    rms_norm_eps = _require_fp32_positive_float(raw, "rms_norm_eps")
    query_pre_attn_scalar = _require_fp32_positive_float(raw, "query_pre_attn_scalar")
    sliding_window = _require_int(raw, "sliding_window", minimum=1)
    sliding_window_pattern = _optional_int(raw, "sliding_window_pattern", 6, minimum=1)
    rope_theta, rope_local_base_freq, rope_linear_factor = _parse_rope_config(raw)
    if num_attention_heads % num_key_value_heads != 0:
        raise ValueError("ShieldGemma 2 num_attention_heads must divide by num_key_value_heads")
    if head_dim % 2 != 0:
        raise ValueError("ShieldGemma 2 head_dim must be even for RoPE")
    layer_types = _parse_layer_types(raw, num_hidden_layers, sliding_window_pattern)
    return TextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=max_position_embeddings,
        rms_norm_eps=rms_norm_eps,
        query_pre_attn_scalar=query_pre_attn_scalar,
        sliding_window=sliding_window,
        sliding_window_pattern=sliding_window_pattern,
        layer_types=layer_types,
        rope_theta=rope_theta,
        rope_local_base_freq=rope_local_base_freq,
        rope_linear_factor=rope_linear_factor,
        attn_logit_softcapping=_optional_positive_float(raw, "attn_logit_softcapping"),
        final_logit_softcapping=_optional_positive_float(raw, "final_logit_softcapping"),
    )


def _parse_preprocess(model_dir: Path, vision: VisionConfig) -> PreprocessConfig:
    raw = read_json_object(model_dir / "preprocessor_config.json")
    _require_str(raw, "image_processor_type", "Gemma3ImageProcessor")
    _require_bool(raw, "do_resize", True)
    _require_bool(raw, "do_rescale", True)
    _require_bool(raw, "do_normalize", True)
    pan_and_scan = raw.get("do_pan_and_scan")
    if pan_and_scan is not None and not (type(pan_and_scan) is bool and pan_and_scan is False):
        raise ValueError(f"ShieldGemma 2 does not support do_pan_and_scan={pan_and_scan!r}")
    resample = _require_int(raw, "resample")
    if resample != RESAMPLE_BILINEAR:
        raise ValueError(f"ShieldGemma 2 requires bilinear resample (2), got {resample}")
    size = raw.get("size")
    if not isinstance(size, dict):
        raise ValueError("ShieldGemma 2 preprocessor size must be an object")
    height = _require_int(size, "height", minimum=1, maximum=_MAX_IMAGE_DIM)
    width = _require_int(size, "width", minimum=1, maximum=_MAX_IMAGE_DIM)
    if height != vision.image_size or width != vision.image_size:
        raise ValueError(
            f"ShieldGemma 2 preprocessor size {(height, width)} must match vision image_size {vision.image_size}"
        )
    rescale_factor = _require_float(raw, "rescale_factor", positive=True)
    with np.errstate(over="ignore", under="ignore"):
        rescale_f32 = float(np.float32(rescale_factor))
    if not math.isfinite(rescale_f32) or rescale_f32 <= 0.0:
        raise ValueError("ShieldGemma 2 rescale_factor must be finite and positive in float32")
    image_mean = _require_triple(raw, "image_mean")
    mean_f32s: list[float] = []
    for idx, mean in enumerate(image_mean):
        with np.errstate(over="ignore"):
            mean_f32 = float(np.float32(mean))
        if not math.isfinite(mean_f32):
            raise ValueError(f"ShieldGemma 2 image_mean[{idx}] overflows float32")
        mean_f32s.append(mean_f32)
    image_std = _require_triple(raw, "image_std", positive=True)
    std_f32s: list[float] = []
    for idx, std in enumerate(image_std):
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            std_f32 = np.float32(std)
            inv_f32 = np.float32(1.0) / std_f32 if std_f32 > np.float32(0.0) else np.float32(math.inf)
        if not math.isfinite(float(std_f32)) or float(std_f32) <= 0.0 or not math.isfinite(float(inv_f32)):
            raise ValueError(f"ShieldGemma 2 image_std[{idx}] is invalid or overflows float32 reciprocal")
        std_f32s.append(float(std_f32))
    # Verify normalized pixel endpoints (uint8 0 and 255) stay finite in float32 arithmetic.
    for idx in range(3):
        m = np.float32(mean_f32s[idx])
        s = np.float32(std_f32s[idx])
        r = np.float32(rescale_f32)
        for pixel in (np.float32(0.0), np.float32(255.0)):
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                rescaled = np.float32(pixel * r)
                shifted = np.float32(rescaled - m)
                normalized = np.float32(shifted / s)
            if not math.isfinite(float(normalized)):
                raise ValueError(
                    f"ShieldGemma 2 normalization overflows float32 at channel {idx}, pixel {int(pixel)}"
                )
    return PreprocessConfig(
        image_height=height,
        image_width=width,
        resample=resample,
        rescale_factor=rescale_f32,
        image_mean=(mean_f32s[0], mean_f32s[1], mean_f32s[2]),
        image_std=(std_f32s[0], std_f32s[1], std_f32s[2]),
    )


def load_config(model_dir: Path) -> ModelConfig:
    config = read_json_object(model_dir / "config.json")
    _require_str(config, "model_type", "shieldgemma2")
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or "ShieldGemma2ForImageClassification" not in architectures:
        raise ValueError("ShieldGemma 2 config architectures must include ShieldGemma2ForImageClassification")

    vision = _parse_vision(config.get("vision_config"))
    text = _parse_text(config.get("text_config"))

    mm_tokens = _require_int(config, "mm_tokens_per_image", minimum=1)
    tokens_per_side = math.isqrt(mm_tokens)
    if tokens_per_side * tokens_per_side != mm_tokens:
        raise ValueError(f"ShieldGemma 2 mm_tokens_per_image must be a perfect square, got {mm_tokens}")
    if vision.grid_size % tokens_per_side != 0:
        raise ValueError(
            f"ShieldGemma 2 vision grid {vision.grid_size} must divide by projector side {tokens_per_side}"
        )

    boi_token_index = _require_int(config, "boi_token_index", minimum=0)
    eoi_token_index = _require_int(config, "eoi_token_index", minimum=0)
    image_token_index = _require_int(config, "image_token_index", minimum=0)
    yes_token_index = _optional_int(config, "yes_token_index", 10784, minimum=0)
    no_token_index = _optional_int(config, "no_token_index", 3771, minimum=0)
    if yes_token_index >= text.vocab_size or no_token_index >= text.vocab_size:
        raise ValueError("ShieldGemma 2 yes/no token indices must lie within text vocab_size")
    if yes_token_index == no_token_index:
        raise ValueError("ShieldGemma 2 yes_token_index and no_token_index must be distinct")

    preprocess = _parse_preprocess(model_dir, vision)

    proc = read_json_object(model_dir / "processor_config.json")
    if "image_seq_length" in proc:
        image_seq_length = _require_int(proc, "image_seq_length", minimum=1)
        if image_seq_length != mm_tokens:
            raise ValueError("ShieldGemma 2 processor image_seq_length must match mm_tokens_per_image")
    policy_map = proc.get("policy_definitions")
    if not isinstance(policy_map, dict) or not policy_map:
        raise ValueError("ShieldGemma 2 processor_config.json must define nonempty policy_definitions")
    policies: list[PolicyDefinition] = []
    for name, desc in policy_map.items():
        if type(name) is not str or not name.strip() or name != name.strip():
            raise ValueError(f"Invalid ShieldGemma 2 policy name: {name!r}")
        if type(desc) is not str or not desc.strip():
            raise ValueError(f"Invalid ShieldGemma 2 policy description for {name!r}")
        policies.append(PolicyDefinition(name=name, description=desc))

    special_raw = read_json_object(model_dir / "special_tokens_map.json")
    special_tokens = SpecialTokens(
        bos_token=_extract_special_token(special_raw, "bos_token"),
        boi_token=_extract_special_token(special_raw, "boi_token"),
        eoi_token=_extract_special_token(special_raw, "eoi_token"),
        image_token=_extract_special_token(special_raw, "image_token"),
    )

    chat_obj = read_json_object(model_dir / "chat_template.json")
    chat_template = _require_str(chat_obj, "chat_template")

    return ModelConfig(
        vision=vision,
        text=text,
        preprocess=preprocess,
        policies=tuple(policies),
        special_tokens=special_tokens,
        chat_template=chat_template,
        mm_tokens_per_image=mm_tokens,
        boi_token_index=boi_token_index,
        eoi_token_index=eoi_token_index,
        image_token_index=image_token_index,
        yes_token_index=yes_token_index,
        no_token_index=no_token_index,
    )
