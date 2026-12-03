# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and preprocessing contract for BridgeTower."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_SUPPORTED_LINK_TOWER_TYPES = frozenset({"add", "scaled_add", "interpolate"})
_BICUBIC_RESAMPLE = 3
_INT32_MAX = 2**31 - 1


def _to_f32(value: float) -> float:
    try:
        return struct.unpack("!f", struct.pack("!f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def load_json_no_duplicates(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file is missing: {path}")

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _require_bool(mapping: dict[str, Any], key: str, default: bool) -> bool:
    if key not in mapping:
        return default
    value = mapping[key]
    if not isinstance(value, bool):
        raise ValueError(f"bridgetower config field {key!r} must be a bool, got {value!r}")
    return value


def _require_int(
    mapping: dict[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int = 1,
    maximum: int = _INT32_MAX,
) -> int:
    if key not in mapping:
        if default is None:
            raise ValueError(f"bridgetower config is missing required integer field {key!r}")
        value = default
    else:
        value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"bridgetower config field {key!r} must be an integer, got {value!r}")
    if value < minimum or value > maximum:
        raise ValueError(
            f"bridgetower config field {key!r}={value} outside [{minimum}, {maximum}]"
        )
    return value


def _require_float(
    mapping: dict[str, Any],
    key: str,
    *,
    default: float | None = None,
    positive: bool = False,
) -> float:
    if key not in mapping:
        if default is None:
            raise ValueError(f"bridgetower config is missing required float field {key!r}")
        value = default
    else:
        value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"bridgetower config field {key!r} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"bridgetower config field {key!r} must be finite, got {value!r}")
    f32 = _to_f32(number)
    if not math.isfinite(f32):
        raise ValueError(f"bridgetower config field {key!r} overflows float32: {value!r}")
    if positive and (number <= 0.0 or f32 <= 0.0):
        raise ValueError(
            f"bridgetower config field {key!r} must be positive in float32, got {value!r}"
        )
    return number


def _require_str(mapping: dict[str, Any], key: str, default: str) -> str:
    if key not in mapping:
        return default
    value = mapping[key]
    if not isinstance(value, str) or not value:
        raise ValueError(f"bridgetower config field {key!r} must be a non-empty string")
    return value


def _require_rgb_tuple(
    mapping: dict[str, Any], key: str, default: tuple[float, float, float], *, positive: bool = False
) -> tuple[float, float, float]:
    if key not in mapping:
        return default
    raw = mapping[key]
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"bridgetower preprocessor field {key!r} must be a 3-element list")
    values: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"bridgetower preprocessor field {key!r} contains non-number {item!r}")
        num = float(item)
        if not math.isfinite(num) or not math.isfinite(_to_f32(num)):
            raise ValueError(f"bridgetower preprocessor field {key!r} must be finite float32")
        if positive and num <= 0.0:
            raise ValueError(f"bridgetower preprocessor field {key!r} must be positive")
        values.append(num)
    return (values[0], values[1], values[2])


def _extract_shortest_edge(mapping: dict[str, Any], key: str, default: int) -> int:
    if key not in mapping:
        return default
    raw = mapping[key]
    if isinstance(raw, bool):
        raise ValueError(f"bridgetower preprocessor field {key!r} must be an int or object")
    if isinstance(raw, int):
        if raw < 1 or raw > _INT32_MAX:
            raise ValueError(f"bridgetower preprocessor field {key!r}={raw} is out of range")
        return raw
    if isinstance(raw, dict):
        if "shortest_edge" not in raw:
            raise ValueError(f"bridgetower preprocessor {key!r} must specify 'shortest_edge'")
        return _require_int(raw, "shortest_edge", minimum=1)
    raise ValueError(f"bridgetower preprocessor field {key!r} has unsupported value {raw!r}")


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    num_hidden_layers: int
    num_channels: int
    patch_size: int
    image_size: int
    layer_norm_eps: float
    share_layernorm: bool
    remove_last_layer: bool

    @property
    def effective_layers(self) -> int:
        return self.num_hidden_layers - 1 if self.remove_last_layer else self.num_hidden_layers

    @property
    def num_attention_heads(self) -> int:
        return self.hidden_size // 64

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_size * self.grid_size

    @property
    def num_positions(self) -> int:
        return self.num_patches + 1


@dataclass(frozen=True)
class TextConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    hidden_act: str
    max_position_embeddings: int
    type_vocab_size: int
    layer_norm_eps: float
    pad_token_id: int
    bos_token_id: int
    eos_token_id: int

    @property
    def max_model_sequence_length(self) -> int:
        return self.max_position_embeddings - self.pad_token_id - 1


@dataclass(frozen=True)
class PreprocessConfig:
    shortest_edge: int
    crop_size: int
    size_divisor: int
    resample: int
    do_resize: bool
    do_center_crop: bool
    do_rescale: bool
    rescale_factor: float
    do_normalize: bool
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]


@dataclass(frozen=True)
class BridgeTowerConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    contrastive_hidden_size: int
    hidden_act: str
    layer_norm_eps: float
    share_cross_modal_transformer_layers: bool
    share_link_tower_layers: bool
    link_tower_type: str
    logit_scale_init_value: float
    vision: VisionConfig
    text: TextConfig
    preprocess: PreprocessConfig

    @property
    def split_index(self) -> int:
        return self.text.num_hidden_layers - self.num_hidden_layers + 1


def resolve_config(model_dir: Path) -> BridgeTowerConfig:
    raw = load_json_no_duplicates(model_dir / "config.json")

    raw_vision = raw.get("vision_config")
    raw_text = raw.get("text_config")
    if not isinstance(raw_vision, dict) or not isinstance(raw_text, dict):
        raise ValueError("bridgetower config.json must define vision_config and text_config")

    vision = VisionConfig(
        hidden_size=_require_int(raw_vision, "hidden_size", default=768, minimum=64),
        num_hidden_layers=_require_int(raw_vision, "num_hidden_layers", default=12, minimum=1),
        num_channels=_require_int(raw_vision, "num_channels", default=3, minimum=3, maximum=3),
        patch_size=_require_int(raw_vision, "patch_size", default=16, minimum=1),
        image_size=_require_int(raw_vision, "image_size", default=288, minimum=1),
        layer_norm_eps=_require_float(raw_vision, "layer_norm_eps", default=1e-5, positive=True),
        share_layernorm=_require_bool(raw_vision, "share_layernorm", True),
        remove_last_layer=_require_bool(raw_vision, "remove_last_layer", False),
    )
    if vision.hidden_size % 64 != 0:
        raise ValueError(
            f"bridgetower vision hidden_size ({vision.hidden_size}) must be a multiple of 64"
        )
    if vision.image_size % vision.patch_size != 0:
        raise ValueError(
            f"bridgetower image_size ({vision.image_size}) must be divisible by "
            f"patch_size ({vision.patch_size})"
        )
    if not vision.share_layernorm:
        raise NotImplementedError("bridgetower requires vision_config.share_layernorm=true")
    if vision.effective_layers < 1:
        raise ValueError("bridgetower vision encoder must have at least 1 effective layer")

    text = TextConfig(
        vocab_size=_require_int(raw_text, "vocab_size", default=50265, minimum=4),
        hidden_size=_require_int(raw_text, "hidden_size", default=768, minimum=1),
        num_hidden_layers=_require_int(raw_text, "num_hidden_layers", default=12, minimum=1),
        num_attention_heads=_require_int(raw_text, "num_attention_heads", default=12, minimum=1),
        intermediate_size=_require_int(raw_text, "intermediate_size", default=3072, minimum=1),
        hidden_act=_require_str(raw_text, "hidden_act", "gelu"),
        max_position_embeddings=_require_int(
            raw_text, "max_position_embeddings", default=514, minimum=4
        ),
        type_vocab_size=_require_int(raw_text, "type_vocab_size", default=1, minimum=1),
        layer_norm_eps=_require_float(raw_text, "layer_norm_eps", default=1e-5, positive=True),
        pad_token_id=_require_int(raw_text, "pad_token_id", default=1, minimum=0),
        bos_token_id=_require_int(raw_text, "bos_token_id", default=0, minimum=0),
        eos_token_id=_require_int(raw_text, "eos_token_id", default=2, minimum=0),
    )
    if text.hidden_size % text.num_attention_heads != 0:
        raise ValueError(
            f"bridgetower text hidden_size ({text.hidden_size}) must be divisible by "
            f"num_attention_heads ({text.num_attention_heads})"
        )
    if text.hidden_act != "gelu":
        raise NotImplementedError(f"bridgetower text supports only hidden_act='gelu', got {text.hidden_act!r}")
    if _require_bool(raw_text, "is_decoder", False):
        raise NotImplementedError("bridgetower text encoder does not support is_decoder=true")
    if _require_bool(raw_text, "add_cross_attention", False):
        raise NotImplementedError(
            "bridgetower text encoder does not support add_cross_attention=true"
        )
    position_type = _require_str(raw_text, "position_embedding_type", "absolute")
    if position_type != "absolute":
        raise NotImplementedError(
            f"bridgetower supports only position_embedding_type='absolute', got {position_type!r}"
        )
    for tok_name, tok_id in (
        ("pad_token_id", text.pad_token_id),
        ("bos_token_id", text.bos_token_id),
        ("eos_token_id", text.eos_token_id),
    ):
        if tok_id >= text.vocab_size:
            raise ValueError(f"bridgetower {tok_name}={tok_id} >= vocab_size={text.vocab_size}")
    if text.max_model_sequence_length < 2:
        raise ValueError(
            f"bridgetower max_position_embeddings ({text.max_position_embeddings}) leaves fewer "
            f"than 2 usable positions after pad_token_id ({text.pad_token_id})"
        )

    hidden_size = _require_int(raw, "hidden_size", default=768, minimum=1)
    num_hidden_layers = _require_int(raw, "num_hidden_layers", default=6, minimum=1)
    num_attention_heads = _require_int(raw, "num_attention_heads", default=12, minimum=1)
    contrastive_hidden_size = _require_int(raw, "contrastive_hidden_size", default=512, minimum=1)
    hidden_act = _require_str(raw, "hidden_act", "gelu")
    layer_norm_eps = _require_float(raw, "layer_norm_eps", default=1e-5, positive=True)
    share_cross = _require_bool(raw, "share_cross_modal_transformer_layers", True)
    share_link = _require_bool(raw, "share_link_tower_layers", False)
    link_tower_type = _require_str(raw, "link_tower_type", "add")
    logit_scale_init_value = _require_float(raw, "logit_scale_init_value", default=2.6592)

    if hidden_size != text.hidden_size:
        raise NotImplementedError(
            f"bridgetower cross-modal hidden_size ({hidden_size}) must match text hidden_size "
            f"({text.hidden_size})"
        )
    if hidden_size % num_attention_heads != 0:
        raise ValueError(
            f"bridgetower hidden_size ({hidden_size}) must be divisible by "
            f"num_attention_heads ({num_attention_heads})"
        )
    if num_attention_heads != text.num_attention_heads:
        raise NotImplementedError(
            f"bridgetower cross-modal num_attention_heads ({num_attention_heads}) must match "
            f"text num_attention_heads ({text.num_attention_heads})"
        )
    if hidden_act != "gelu":
        raise NotImplementedError(f"bridgetower supports only hidden_act='gelu', got {hidden_act!r}")
    if link_tower_type not in _SUPPORTED_LINK_TOWER_TYPES:
        raise NotImplementedError(f"bridgetower unsupported link_tower_type={link_tower_type!r}")
    if vision.effective_layers != text.num_hidden_layers:
        raise NotImplementedError(
            f"bridgetower requires equal vision ({vision.effective_layers}) and text "
            f"({text.num_hidden_layers}) layer counts"
        )
    if num_hidden_layers > text.num_hidden_layers:
        raise ValueError(
            f"bridgetower cross-modal layers ({num_hidden_layers}) exceed unimodal layers "
            f"({text.num_hidden_layers})"
        )

    raw_pre = load_json_no_duplicates(model_dir / "preprocessor_config.json")
    shortest_edge = _extract_shortest_edge(raw_pre, "size", vision.image_size)
    crop_size = (
        _extract_shortest_edge(raw_pre, "crop_size", shortest_edge)
        if "crop_size" in raw_pre and raw_pre["crop_size"] is not None
        else shortest_edge
    )
    preprocess = PreprocessConfig(
        shortest_edge=shortest_edge,
        crop_size=crop_size,
        size_divisor=_require_int(raw_pre, "size_divisor", default=32, minimum=1),
        resample=_require_int(raw_pre, "resample", default=_BICUBIC_RESAMPLE, minimum=0),
        do_resize=_require_bool(raw_pre, "do_resize", True),
        do_center_crop=_require_bool(raw_pre, "do_center_crop", True),
        do_rescale=_require_bool(raw_pre, "do_rescale", True),
        rescale_factor=_require_float(raw_pre, "rescale_factor", default=1.0 / 255.0, positive=True),
        do_normalize=_require_bool(raw_pre, "do_normalize", True),
        image_mean=_require_rgb_tuple(raw_pre, "image_mean", OPENAI_CLIP_MEAN),
        image_std=_require_rgb_tuple(raw_pre, "image_std", OPENAI_CLIP_STD, positive=True),
    )

    if not preprocess.do_resize or not preprocess.do_center_crop:
        raise NotImplementedError("bridgetower requires do_resize=true and do_center_crop=true")
    if not preprocess.do_rescale or not preprocess.do_normalize:
        raise NotImplementedError("bridgetower requires do_rescale=true and do_normalize=true")
    if preprocess.resample != _BICUBIC_RESAMPLE:
        raise NotImplementedError(
            f"bridgetower is qualified for bicubic resize (3) only, got {preprocess.resample}"
        )
    if preprocess.crop_size != vision.image_size:
        raise ValueError(
            f"bridgetower crop_size ({preprocess.crop_size}) must equal vision.image_size "
            f"({vision.image_size})"
        )
    if preprocess.shortest_edge < preprocess.size_divisor:
        raise ValueError(
            f"bridgetower shortest_edge ({preprocess.shortest_edge}) must be >= size_divisor "
            f"({preprocess.size_divisor}) so resized dimensions remain positive"
        )

    # Validate derived float32 preprocessing arithmetic over the full 8-bit pixel range.
    brightest = _to_f32(255.0 * _to_f32(preprocess.rescale_factor))
    if not math.isfinite(brightest) or brightest <= 0.0:
        raise ValueError("bridgetower rescale_factor overflows or underflows in float32")
    for mean_v, std_v in zip(preprocess.image_mean, preprocess.image_std):
        mean_f = _to_f32(mean_v)
        std_f = _to_f32(std_v)
        if std_f <= 0.0 or not math.isfinite(_to_f32(1.0 / std_f)):
            raise ValueError("bridgetower image_std is invalid in float32")
        for sample in (0.0, brightest):
            normed = _to_f32(_to_f32(sample - mean_f) / std_f)
            if not math.isfinite(normed):
                raise ValueError("bridgetower pixel normalization overflows float32")

    return BridgeTowerConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        contrastive_hidden_size=contrastive_hidden_size,
        hidden_act=hidden_act,
        layer_norm_eps=layer_norm_eps,
        share_cross_modal_transformer_layers=share_cross,
        share_link_tower_layers=share_link,
        link_tower_type=link_tower_type,
        logit_scale_init_value=logit_scale_init_value,
        vision=vision,
        text=text,
        preprocess=preprocess,
    )
