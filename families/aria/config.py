# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict checkpoint and processor configuration parsing for the Aria family."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ml_dtypes
import numpy as np

_CANONICAL_UINT = re.compile(r"0|[1-9][0-9]*")
_SUPPORTED_IMAGE_SIZES = frozenset({490, 980})
_DEFAULT_MEAN = (0.5, 0.5, 0.5)
_DEFAULT_STD = (0.5, 0.5, 0.5)
_DEFAULT_RESCALE = 1.0 / 255.0
_PROCESSOR_KNOWN = frozenset(
    {
        "_transform",
        "auto_map",
        "do_convert_rgb",
        "do_normalize",
        "do_rescale",
        "image_mean",
        "image_processor_type",
        "image_std",
        "max_image_size",
        "min_image_size",
        "processor_class",
        "resample",
        "rescale_factor",
        "split_image",
        "split_resolutions",
    }
)


def parse_strict_json_bytes(data: bytes, name: str) -> dict[str, Any]:
    """Parse one UTF-8 JSON object from bytes, rejecting duplicate keys and non-object roots."""

    def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"aria {name} contains duplicate key {key!r}")
            result[key] = value
        return result

    raw = json.loads(data.decode("utf-8"), object_pairs_hook=_no_duplicates)
    if not isinstance(raw, dict):
        raise ValueError(f"aria {name} root must be a JSON object")
    return raw


def load_strict_json(path: Path) -> dict[str, Any]:
    """Parse one JSON object, rejecting duplicate keys and non-object roots."""
    if not path.is_file():
        raise FileNotFoundError(f"aria requires {path.name} in {path.parent}")
    return parse_strict_json_bytes(path.read_bytes(), path.name)


def _require_int(
    mapping: dict[str, Any],
    key: str,
    *,
    default: int | None = None,
    minimum: int | None = None,
    maximum: int | None = None,
    context: str,
) -> int:
    if key not in mapping:
        if default is None:
            raise ValueError(f"aria {context} is missing required integer {key!r}")
        value = default
    else:
        value = mapping[key]
    if type(value) is not int:
        raise ValueError(f"aria {context}.{key} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"aria {context}.{key}={value} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"aria {context}.{key}={value} must be <= {maximum}")
    return value


def _require_bool(
    mapping: dict[str, Any],
    key: str,
    *,
    default: bool,
    expected: bool | None = None,
    context: str,
) -> bool:
    value = mapping.get(key, default) if key in mapping else default
    if type(value) is not bool:
        raise ValueError(f"aria {context}.{key} must be a boolean, got {value!r}")
    if expected is not None and value is not expected:
        raise ValueError(f"aria supports {context}.{key}={expected!r}, got {value!r}")
    return value


def _require_float(
    mapping: dict[str, Any],
    key: str,
    *,
    default: float | None = None,
    positive: bool = False,
    context: str,
) -> float:
    if key not in mapping:
        if default is None:
            raise ValueError(f"aria {context} is missing required number {key!r}")
        value = default
    else:
        value = mapping[key]
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"aria {context}.{key} must be a finite number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"aria {context}.{key} must be finite, got {value!r}")
    f32 = np.float32(result)
    if not np.isfinite(f32):
        raise ValueError(f"aria {context}.{key} overflows float32, got {value!r}")
    if positive and (result <= 0.0 or f32 <= np.float32(0.0)):
        raise ValueError(f"aria {context}.{key} must be positive in float32, got {result}")
    return result


def _parse_int_map(raw: Any, *, context: str) -> dict[int, int]:
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"aria {context} must be a non-empty JSON object")
    parsed: dict[int, int] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not _CANONICAL_UINT.fullmatch(key):
            raise ValueError(f"aria {context} key must be a canonical decimal integer, got {key!r}")
        if type(value) is not int or value <= 0:
            raise ValueError(f"aria {context}[{key!r}] must be a positive integer, got {value!r}")
        parsed[int(key)] = value
    return parsed


def _parse_rgb_triplet(raw: Any, *, context: str, positive: bool = False) -> tuple[float, float, float]:
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(f"aria {context} must be a 3-element list of finite numbers")
    out: list[float] = []
    for item in raw:
        if type(item) is bool or not isinstance(item, (int, float)):
            raise ValueError(f"aria {context} entries must be finite numbers, got {item!r}")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"aria {context} entries must be finite, got {item!r}")
        if positive:
            if val <= 0.0:
                raise ValueError(f"aria {context} entries must be positive, got {val}")
            f32 = np.float32(val)
            if not np.isfinite(f32) or f32 <= np.float32(0.0):
                raise ValueError(f"aria {context} entry {val} overflows or underflows in float32")
            with np.errstate(over="ignore", divide="ignore"):
                inv = np.float32(1.0) / f32
            if not np.isfinite(inv):
                raise ValueError(f"aria {context} entry {val} reciprocal overflows in float32")
        else:
            if not np.isfinite(np.float32(val)):
                raise ValueError(f"aria {context} entry {val} overflows in float32")
        out.append(val)
    return (out[0], out[1], out[2])


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_channels: int
    image_size: int
    patch_size: int
    hidden_act: str
    layer_norm_eps: float

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_positions(self) -> int:
        return self.patches_per_side * self.patches_per_side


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
    rope_theta: float
    moe_num_experts: int
    moe_topk: int
    moe_num_shared_experts: int
    hidden_act: str
    tie_word_embeddings: bool

    @property
    def shared_intermediate_size(self) -> int:
        return self.intermediate_size * self.moe_num_shared_experts

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim


@dataclass(frozen=True)
class ProcessorConfig:
    max_image_size: int
    min_image_size: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    tokens_per_image: int
    patch_grid_side: int

    @property
    def num_patches(self) -> int:
        return self.patch_grid_side * self.patch_grid_side


@dataclass(frozen=True)
class ModelConfig:
    vision: VisionConfig
    text: TextConfig
    processor: ProcessorConfig
    image_token_index: int
    vision_feature_layer: int
    projector_patch_to_query: dict[int, int]
    max_projector_queries: int
    eos_token_ids: tuple[int, ...]

    @property
    def active_vision_layers(self) -> int:
        """Number of encoder layers executed to produce ``vision_feature_layer``."""
        if self.vision_feature_layer < 0:
            return self.vision.num_hidden_layers + 1 + self.vision_feature_layer
        return self.vision_feature_layer

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> ModelConfig:
        root = Path(model_dir)
        raw = load_strict_json(root / "config.json")
        if raw.get("model_type") != "aria":
            raise ValueError(f"aria expects model_type='aria', got {raw.get('model_type')!r}")
        archs = raw.get("architectures")
        if archs is not None and (
            not isinstance(archs, list) or "AriaForConditionalGeneration" not in archs
        ):
            raise ValueError(f"aria supports AriaForConditionalGeneration, got {archs!r}")

        vision_raw = raw.get("vision_config")
        if not isinstance(vision_raw, dict):
            raise ValueError("aria config.json must contain a vision_config object")
        if vision_raw.get("model_type", "idefics3_vision") != "idefics3_vision":
            raise ValueError(
                f"aria supports idefics3_vision vision_config, got {vision_raw.get('model_type')!r}"
            )
        # Match Idefics3VisionConfig: num_attention_heads defaults to 16; reject a legacy
        # attention_heads field that disagrees with num_attention_heads (or the default 16).
        vision_heads = _require_int(
            vision_raw, "num_attention_heads", default=16, minimum=1, context="vision_config"
        )
        if "attention_heads" in vision_raw:
            legacy_heads = _require_int(
                vision_raw, "attention_heads", minimum=1, context="vision_config"
            )
            if legacy_heads != vision_heads:
                raise ValueError(
                    f"aria vision_config.attention_heads={legacy_heads} disagrees with "
                    f"num_attention_heads={vision_heads}"
                )
        vision_hidden = _require_int(
            vision_raw, "hidden_size", default=1152, minimum=1, maximum=32768, context="vision_config"
        )
        vision_inter = _require_int(
            vision_raw, "intermediate_size", default=3072, minimum=1, maximum=131072, context="vision_config"
        )
        vision_layers = _require_int(
            vision_raw, "num_hidden_layers", default=12, minimum=1, maximum=256, context="vision_config"
        )
        vision_channels = _require_int(
            vision_raw, "num_channels", default=3, minimum=3, maximum=3, context="vision_config"
        )
        vision_image_size = _require_int(
            vision_raw, "image_size", default=224, minimum=14, maximum=4096, context="vision_config"
        )
        vision_patch_size = _require_int(
            vision_raw, "patch_size", default=32, minimum=1, maximum=128, context="vision_config"
        )
        if vision_hidden % vision_heads != 0:
            raise ValueError("aria vision_config.hidden_size must be divisible by attention heads")
        if vision_image_size % vision_patch_size != 0:
            raise ValueError("aria vision_config.image_size must be divisible by patch_size")
        if vision_image_size // vision_patch_size > 512:
            raise ValueError("aria vision_config patches_per_side exceeds runtime limit 512")
        vision_act = vision_raw.get("hidden_act", "gelu_pytorch_tanh")
        if vision_act not in ("gelu_pytorch_tanh", "gelu_new"):
            raise ValueError(f"aria does not implement vision hidden_act={vision_act!r}")
        vision_eps = _require_float(
            vision_raw, "layer_norm_eps", default=1e-6, positive=True, context="vision_config"
        )
        vision = VisionConfig(
            hidden_size=vision_hidden,
            intermediate_size=vision_inter,
            num_hidden_layers=vision_layers,
            num_attention_heads=vision_heads,
            num_channels=vision_channels,
            image_size=vision_image_size,
            patch_size=vision_patch_size,
            hidden_act=vision_act,
            layer_norm_eps=vision_eps,
        )

        text_raw = raw.get("text_config")
        if not isinstance(text_raw, dict):
            raise ValueError("aria config.json must contain a text_config object")
        if text_raw.get("model_type", "aria_text") != "aria_text":
            raise ValueError(
                f"aria supports aria_text text_config, got {text_raw.get('model_type')!r}"
            )
        _require_bool(text_raw, "attention_bias", default=False, expected=False, context="text_config")
        _require_bool(text_raw, "mlp_bias", default=False, expected=False, context="text_config")
        tie_top = _require_bool(raw, "tie_word_embeddings", default=False, context="config")
        tie_text = _require_bool(
            text_raw, "tie_word_embeddings", default=tie_top, context="text_config"
        )
        if tie_top or tie_text:
            raise ValueError("aria supports untied word embeddings (tie_word_embeddings=False)")
        text_act = text_raw.get("hidden_act", "silu")
        if text_act != "silu":
            raise ValueError(f"aria text_config supports hidden_act='silu', got {text_act!r}")
        vocab_size = _require_int(
            text_raw, "vocab_size", minimum=1, maximum=512000, context="text_config"
        )
        hidden_size = _require_int(
            text_raw, "hidden_size", minimum=2, maximum=32768, context="text_config"
        )
        intermediate_size = _require_int(
            text_raw, "intermediate_size", minimum=1, maximum=131072, context="text_config"
        )
        num_layers = _require_int(
            text_raw, "num_hidden_layers", minimum=1, maximum=256, context="text_config"
        )
        num_heads = _require_int(text_raw, "num_attention_heads", minimum=1, context="text_config")
        if text_raw.get("num_key_value_heads") is None:
            num_kv_heads = num_heads
        else:
            num_kv_heads = _require_int(
                text_raw, "num_key_value_heads", minimum=1, context="text_config"
            )
        if num_heads % num_kv_heads != 0:
            raise ValueError("aria text_config.num_attention_heads must be divisible by num_key_value_heads")
        if "head_dim" in text_raw and text_raw["head_dim"] is not None:
            head_dim = _require_int(text_raw, "head_dim", minimum=2, context="text_config")
        else:
            if hidden_size % num_heads != 0:
                raise ValueError("aria text_config.hidden_size must be divisible by num_attention_heads")
            head_dim = hidden_size // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"aria text_config.head_dim must be even for RoPE, got {head_dim}")
        if num_heads * head_dim != hidden_size:
            raise ValueError("aria requires num_attention_heads * head_dim == hidden_size")
        if num_kv_heads * head_dim > 32768:
            raise ValueError("aria text_config kv_width exceeds runtime limit 32768")
        max_pos = _require_int(
            text_raw, "max_position_embeddings", minimum=16, context="text_config"
        )
        rms_eps = _require_float(
            text_raw, "rms_norm_eps", default=1e-6, positive=True, context="text_config"
        )
        rope_params = text_raw.get("rope_parameters")
        if rope_params is not None:
            if not isinstance(rope_params, dict):
                raise ValueError("aria text_config.rope_parameters must be an object")
            if rope_params.get("rope_type", "default") != "default":
                raise ValueError(
                    f"aria supports default RoPE only, got rope_type={rope_params.get('rope_type')!r}"
                )
            rope_theta = _require_float(
                rope_params, "rope_theta", default=10000.0, positive=True, context="rope_parameters"
            )
            if "rope_theta" in text_raw:
                top_theta = _require_float(
                    text_raw, "rope_theta", positive=True, context="text_config"
                )
                if top_theta != rope_theta:
                    raise ValueError("aria text_config.rope_theta disagrees with rope_parameters")
        else:
            rope_theta = _require_float(
                text_raw, "rope_theta", default=10000.0, positive=True, context="text_config"
            )
        if text_raw.get("rope_scaling") is not None:
            raise ValueError("aria does not implement rope_scaling")
        moe_num_experts = _require_int(
            text_raw, "moe_num_experts", default=8, minimum=1, context="text_config"
        )
        max_trt_topk = min(moe_num_experts, 3840)
        moe_topk = _require_int(
            text_raw, "moe_topk", default=2, minimum=1, maximum=max_trt_topk, context="text_config"
        )
        if "num_experts_per_tok" in text_raw:
            alt_topk = _require_int(
                text_raw,
                "num_experts_per_tok",
                minimum=1,
                maximum=max_trt_topk,
                context="text_config",
            )
            if alt_topk != moe_topk:
                raise ValueError("aria text_config.moe_topk disagrees with num_experts_per_tok")
        moe_shared = _require_int(
            text_raw, "moe_num_shared_experts", default=2, minimum=1, context="text_config"
        )
        text = TextConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=max_pos,
            rms_norm_eps=rms_eps,
            rope_theta=rope_theta,
            moe_num_experts=moe_num_experts,
            moe_topk=moe_topk,
            moe_num_shared_experts=moe_shared,
            hidden_act=text_act,
            tie_word_embeddings=False,
        )

        if "image_token_index" in raw and "image_token_id" in raw:
            image_token_index = _require_int(
                raw, "image_token_index", minimum=0, maximum=vocab_size - 1, context="config"
            )
            alt_img_id = _require_int(
                raw, "image_token_id", minimum=0, maximum=vocab_size - 1, context="config"
            )
            if alt_img_id != image_token_index:
                raise ValueError("aria config image_token_index disagrees with image_token_id")
        elif "image_token_index" in raw:
            image_token_index = _require_int(
                raw, "image_token_index", minimum=0, maximum=vocab_size - 1, context="config"
            )
        elif "image_token_id" in raw:
            image_token_index = _require_int(
                raw, "image_token_id", minimum=0, maximum=vocab_size - 1, context="config"
            )
        else:
            image_token_index = 9
            if not 0 <= image_token_index < vocab_size:
                raise ValueError(f"aria default image_token_index=9 outside vocab_size={vocab_size}")
        vfl = _require_int(raw, "vision_feature_layer", default=-1, context="config")
        if vfl < 0:
            active_layers = vision.num_hidden_layers + 1 + vfl
        else:
            active_layers = vfl
        if not 1 <= active_layers <= vision.num_hidden_layers:
            raise ValueError(
                f"aria vision_feature_layer={vfl} selects {active_layers} layers outside "
                f"[1, {vision.num_hidden_layers}]"
            )

        patch_map_raw = raw.get("projector_patch_to_query_dict", {"1225": 128, "4900": 256})
        patch_to_query = _parse_int_map(patch_map_raw, context="projector_patch_to_query_dict")
        max_queries = max(patch_to_query.values())

        processor = cls._parse_processor(root, vision, patch_to_query)
        eos_ids = cls._parse_eos(root, vocab_size)

        return cls(
            vision=vision,
            text=text,
            processor=processor,
            image_token_index=image_token_index,
            vision_feature_layer=vfl,
            projector_patch_to_query=patch_to_query,
            max_projector_queries=max_queries,
            eos_token_ids=eos_ids,
        )

    @staticmethod
    def _parse_processor(
        root: Path,
        vision: VisionConfig,
        patch_to_query: dict[int, int],
    ) -> ProcessorConfig:
        pre = load_strict_json(root / "preprocessor_config.json")
        unknown = set(pre) - _PROCESSOR_KNOWN
        if unknown:
            raise ValueError(f"aria does not implement preprocessor_config keys {sorted(unknown)}")
        _require_bool(pre, "do_convert_rgb", default=True, expected=True, context="preprocessor_config")
        _require_bool(pre, "do_normalize", default=True, expected=True, context="preprocessor_config")
        _require_bool(pre, "do_rescale", default=True, expected=True, context="preprocessor_config")
        _require_bool(pre, "split_image", default=False, expected=False, context="preprocessor_config")
        if "rescale_factor" in pre:
            scale = _require_float(pre, "rescale_factor", positive=True, context="preprocessor_config")
            if not math.isclose(scale, _DEFAULT_RESCALE, rel_tol=1e-7, abs_tol=1e-9):
                raise ValueError(f"aria implements rescale_factor=1/255, got {scale}")
        resample = _require_int(pre, "resample", default=3, minimum=3, maximum=3, context="preprocessor_config")
        if resample != 3:
            raise ValueError(f"aria implements PIL BICUBIC (resample=3), got {resample}")
        max_image_size = _require_int(
            pre, "max_image_size", default=980, minimum=1, context="preprocessor_config"
        )
        if max_image_size not in _SUPPORTED_IMAGE_SIZES and max_image_size != vision.image_size:
            raise ValueError(
                f"aria preprocessor max_image_size={max_image_size} is unsupported "
                f"(expected 490, 980, or vision_config.image_size={vision.image_size})"
            )
        if max_image_size % vision.patch_size != 0:
            raise ValueError("aria preprocessor max_image_size must be divisible by vision patch_size")
        min_image_size = _require_int(
            pre,
            "min_image_size",
            default=336,
            minimum=1,
            maximum=max_image_size,
            context="preprocessor_config",
        )
        mean = _parse_rgb_triplet(
            pre.get("image_mean", list(_DEFAULT_MEAN)), context="preprocessor_config.image_mean"
        )
        std = _parse_rgb_triplet(
            pre.get("image_std", list(_DEFAULT_STD)),
            context="preprocessor_config.image_std",
            positive=True,
        )
        with np.errstate(over="ignore", invalid="ignore"):
            for ch_mean, ch_std in zip(mean, std, strict=True):
                inv_std = np.float32(1.0) / np.float32(ch_std)
                for endpoint in (np.float32(0.0), np.float32(1.0)):
                    normalized = (endpoint - np.float32(ch_mean)) * inv_std
                    if not np.isfinite(normalized) or not np.isfinite(ml_dtypes.bfloat16(normalized)):
                        raise ValueError(
                            f"aria image normalization overflows float32/bfloat16 for "
                            f"mean={ch_mean}, std={ch_std}"
                        )
        grid_side = max_image_size // vision.patch_size
        num_patches = grid_side * grid_side
        if max_image_size > 4096 or grid_side > 512 or num_patches > 262144:
            raise ValueError("aria image grid exceeds runtime bounds")
        if num_patches not in patch_to_query:
            raise ValueError(
                f"aria patch count {num_patches} for max_image_size={max_image_size} "
                f"is not in projector_patch_to_query_dict {sorted(patch_to_query)}"
            )
        tokens_per_image = patch_to_query[num_patches]
        if tokens_per_image > 4096:
            raise ValueError("aria tokens_per_image exceeds runtime limit 4096")

        proc_path = root / "processor_config.json"
        if proc_path.is_file():
            proc = load_strict_json(proc_path)
            size_conv = (
                _parse_int_map(proc["size_conversion"], context="processor_config.size_conversion")
                if "size_conversion" in proc
                else {490: 128, 980: 256}
            )
        else:
            size_conv = {490: 128, 980: 256}
        if max_image_size not in size_conv or size_conv[max_image_size] != tokens_per_image:
            raise ValueError(
                f"aria processor_config.size_conversion[{max_image_size}] disagrees with "
                f"projector_patch_to_query_dict[{num_patches}]={tokens_per_image}"
            )

        return ProcessorConfig(
            max_image_size=max_image_size,
            min_image_size=min_image_size,
            image_mean=mean,
            image_std=std,
            tokens_per_image=tokens_per_image,
            patch_grid_side=grid_side,
        )

    @staticmethod
    def _parse_eos(root: Path, vocab_size: int) -> tuple[int, ...]:
        gen = load_strict_json(root / "generation_config.json")
        if "eos_token_id" not in gen or gen["eos_token_id"] is None:
            raise ValueError("aria generation_config.json must specify eos_token_id")
        value = gen["eos_token_id"]
        ids = [value] if type(value) is int else value
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(i) is not int or not 0 <= i < vocab_size for i in ids)
        ):
            raise ValueError(
                f"aria generation_config.json eos_token_id must contain integers in [0, {vocab_size})"
            )
        # Preserve order while rejecting duplicates.
        if len(set(ids)) != len(ids):
            raise ValueError("aria generation_config.json eos_token_id contains duplicate ids")
        return tuple(ids)
