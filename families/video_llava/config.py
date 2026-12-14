# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration parsing for Video-LLaVA checkpoints."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

OPENAI_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_MISSING = object()


def _object(value, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _int(document: dict, name: str, low: int, high: int, *, default=_MISSING) -> int:
    value = document.get(name, default)
    if value is _MISSING:
        raise ValueError(f"Missing required integer field {name}")
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _positive(document: dict, name: str, *, default=_MISSING) -> float:
    value = document.get(name, default)
    if value is _MISSING:
        raise ValueError(f"Missing required positive field {name}")
    if type(value) not in (float, int) or not math.isfinite(value) or not 1e-30 <= float(value) <= 1e30:
        raise ValueError(f"{name} must be a finite positive number in [1e-30, 1e30]")
    return float(value)


def _require(document: dict, name: str, expected, *, default=_MISSING) -> None:
    value = document.get(name, default)
    if value is _MISSING:
        raise ValueError(f"Missing required field {name}")
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"{name} must be {expected!r}")


def _unique_items(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON member {key!r}")
        result[key] = value
    return result


def _reject_json_constant(token: str):
    raise ValueError(f"Non-standard JSON constant {token!r} is not allowed")


def parse_json(content: bytes | str, name: str) -> dict:
    return _object(
        json.loads(content, object_pairs_hook=_unique_items, parse_constant=_reject_json_constant),
        name,
    )


def read_json(path: Path) -> dict:
    return parse_json(path.read_bytes(), path.name)


@dataclass(frozen=True)
class VisionConfig:
    image_size: int
    patch_size: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    layer_norm_eps: float

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.patches_per_side * self.patches_per_side

    @property
    def num_positions(self) -> int:
        return self.num_patches + 1

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_width(self) -> int:
        return self.num_key_value_heads * self.head_dim


@dataclass(frozen=True)
class PreprocessorConfig:
    image_size: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]


@dataclass(frozen=True)
class ModelConfig:
    vision: VisionConfig
    text: TextConfig
    vision_feature_layer: int
    image_token_id: int
    video_token_id: int
    bos_token_id: int
    eos_token_id: int

    @property
    def vision_encoder_layers(self) -> int:
        # CLIPVisionTransformer hidden_states[0] is pre_layrnorm and
        # hidden_states[k + 1] is encoder layer k; layer -2 runs layers 0..N-2.
        return self.vision.num_hidden_layers + self.vision_feature_layer + 1

    @classmethod
    def from_dir(cls, root: Path) -> ModelConfig:
        return cls.parse(read_json(root / "config.json"), read_json(root / "generation_config.json"))

    @classmethod
    def parse(cls, document: dict, generation: dict) -> ModelConfig:
        _object(document, "config.json")
        _object(generation, "generation_config.json")
        _require(document, "model_type", "video_llava")
        architectures = document.get("architectures")
        if architectures is not None and (
            not isinstance(architectures, list)
            or architectures != ["VideoLlavaForConditionalGeneration"]
        ):
            raise ValueError("architectures must be ['VideoLlavaForConditionalGeneration']")
        _require(document, "vision_feature_layer", -2, default=-2)
        _require(document, "vision_feature_select_strategy", "default", default="default")
        _require(document, "projector_hidden_act", "gelu", default="gelu")
        _require(document, "multimodal_projector_bias", True, default=True)
        _require(document, "tie_word_embeddings", False, default=False)
        if document.get("quantization_config") is not None:
            raise ValueError("Video-LLaVA requires unquantized checkpoint weights")

        # Match Transformers VideoLlavaConfig + CLIPVisionConfig defaults when omitted.
        raw_vision = document.get("vision_config")
        if raw_vision is None:
            vision_doc = {
                "model_type": "clip_vision_model",
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 24,
                "num_attention_heads": 16,
            }
        else:
            vision_doc = _object(raw_vision, "vision_config")
        _require(vision_doc, "model_type", "clip_vision_model", default="clip_vision_model")
        _require(vision_doc, "num_channels", 3, default=3)
        _require(vision_doc, "hidden_act", "quick_gelu", default="quick_gelu")
        vision_heads = _int(vision_doc, "num_attention_heads", 1, 32, default=12)
        vision = VisionConfig(
            image_size=_int(vision_doc, "image_size", 14, 512, default=224),
            patch_size=_int(vision_doc, "patch_size", 1, 64, default=32),
            hidden_size=_int(vision_doc, "hidden_size", vision_heads, 4096, default=768),
            intermediate_size=_int(vision_doc, "intermediate_size", 1, 32768, default=3072),
            num_attention_heads=vision_heads,
            num_hidden_layers=_int(vision_doc, "num_hidden_layers", 2, 64, default=12),
            layer_norm_eps=_positive(vision_doc, "layer_norm_eps", default=1e-5),
        )
        if vision.image_size % vision.patch_size != 0:
            raise ValueError("Vision image_size must be divisible by patch_size")
        if vision.hidden_size % vision_heads != 0:
            raise ValueError("Vision hidden_size must be divisible by num_attention_heads")
        if not 1 <= vision.patches_per_side <= 32:
            raise ValueError("Vision image_size and patch_size must give 1-32 patches per side")

        if "image_seq_length" in document:
            _require(document, "image_seq_length", vision.num_patches)
        if "video_seq_length" in document:
            video_seq = _int(document, "video_seq_length", vision.num_positions, 65536)
            if video_seq % vision.num_positions != 0:
                raise ValueError("video_seq_length must be a multiple of patches + 1")

        # Match Transformers VideoLlavaConfig + LlamaConfig defaults when omitted.
        raw_text = document.get("text_config")
        text_doc = {} if raw_text is None else _object(raw_text, "text_config")
        _require(text_doc, "model_type", "llama", default="llama")
        _require(text_doc, "hidden_act", "silu", default="silu")
        _require(text_doc, "attention_bias", False, default=False)
        _require(text_doc, "mlp_bias", False, default=False)
        _require(text_doc, "tie_word_embeddings", False, default=False)
        if text_doc.get("quantization_config") is not None or text_doc.get("rope_scaling") is not None:
            raise ValueError("Video-LLaVA supports only unquantized Llama with default RoPE")
        text_heads = _int(text_doc, "num_attention_heads", 1, 64, default=32)
        if "rope_parameters" in text_doc:
            rope_doc = _object(text_doc["rope_parameters"], "rope_parameters")
            _require(rope_doc, "rope_type", "default", default="default")
            rope_theta = _positive(
                rope_doc, "rope_theta", default=_positive(text_doc, "rope_theta", default=10000.0)
            )
        else:
            rope_theta = _positive(text_doc, "rope_theta", default=10000.0)
        text = TextConfig(
            hidden_size=_int(text_doc, "hidden_size", text_heads, 8192, default=4096),
            intermediate_size=_int(text_doc, "intermediate_size", 1, 65536, default=11008),
            num_attention_heads=text_heads,
            num_key_value_heads=_int(
                text_doc, "num_key_value_heads", 1, text_heads, default=text_heads
            ),
            num_hidden_layers=_int(text_doc, "num_hidden_layers", 1, 80, default=32),
            vocab_size=_int(text_doc, "vocab_size", 1, 262144, default=32000),
            max_position_embeddings=_int(
                text_doc, "max_position_embeddings", 1, 32768, default=2048
            ),
            rms_norm_eps=_positive(text_doc, "rms_norm_eps", default=1e-6),
            rope_theta=rope_theta,
        )
        if text.hidden_size % (2 * text_heads) != 0:
            raise ValueError("Text hidden_size must give an even attention head width")
        if text_heads % text.num_key_value_heads != 0:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        if "head_dim" in text_doc:
            _require(text_doc, "head_dim", text.head_dim)

        image_token_id = _int(document, "image_token_index", 0, text.vocab_size - 1, default=32000)
        video_token_id = _int(document, "video_token_index", 0, text.vocab_size - 1, default=32001)
        bos_token_id = _int(generation, "bos_token_id", 0, text.vocab_size - 1)
        eos_token_id = _int(generation, "eos_token_id", 0, text.vocab_size - 1)
        if len({image_token_id, video_token_id, bos_token_id, eos_token_id}) != 4:
            raise ValueError("Image, video, BOS and EOS token IDs must be distinct")

        return cls(
            vision=vision,
            text=text,
            vision_feature_layer=-2,
            image_token_id=image_token_id,
            video_token_id=video_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def parse_preprocessor(document: dict, model: ModelConfig) -> PreprocessorConfig:
    _object(document, "preprocessor_config.json")
    _require(document, "do_resize", True, default=True)
    _require(document, "do_center_crop", True, default=True)
    _require(document, "do_rescale", True, default=True)
    _require(document, "do_normalize", True, default=True)
    _require(document, "do_convert_rgb", True, default=True)
    _require(document, "resample", 3, default=3)

    size = _object(document.get("size", {"shortest_edge": model.vision.image_size}), "size")
    if set(size) != {"shortest_edge"} or _int(size, "shortest_edge", 1, 512) != model.vision.image_size:
        raise ValueError("preprocessor size must be {'shortest_edge': vision.image_size}")

    crop = _object(
        document.get("crop_size", {"height": model.vision.image_size, "width": model.vision.image_size}),
        "crop_size",
    )
    if (
        set(crop) != {"height", "width"}
        or _int(crop, "height", 1, 512) != model.vision.image_size
        or _int(crop, "width", 1, 512) != model.vision.image_size
    ):
        raise ValueError("preprocessor crop_size must match vision.image_size")

    rescale = _positive(document, "rescale_factor", default=1.0 / 255.0)
    if not math.isclose(rescale, 1.0 / 255.0, rel_tol=1e-7, abs_tol=1e-10):
        raise ValueError("preprocessor rescale_factor must equal 1/255")

    mean = _rgb_floats(document.get("image_mean", list(OPENAI_CLIP_MEAN)), "image_mean", positive=False)
    std = _rgb_floats(document.get("image_std", list(OPENAI_CLIP_STD)), "image_std", positive=True)
    for m, s in zip(mean, std):
        # Mirror native float32 arithmetic in runtime/plugin.cpp exactly.
        m32, s32 = _f32(m), _f32(s)
        if not math.isfinite(m32) or not math.isfinite(s32) or not 1e-6 <= s32 <= 1e6 or abs(m32) > 1e6:
            raise ValueError("preprocessor image_mean / image_std exceeds float32 bounds")
        for endpoint in (0.0, 1.0):
            normalized = _f32(_f32(endpoint - m32) / s32)
            if not math.isfinite(normalized) or abs(normalized) > 1e6:
                raise ValueError("preprocessor image_mean / image_std produces non-finite pixels")
    return PreprocessorConfig(image_size=model.vision.image_size, image_mean=mean, image_std=std)


def _rgb_floats(value, name: str, *, positive: bool) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-element list")
    out = []
    for item in value:
        if type(item) not in (float, int) or not math.isfinite(item):
            raise ValueError(f"{name} elements must be finite numbers")
        val = float(item)
        if positive and not 1e-6 <= val <= 1e6:
            raise ValueError(f"{name} elements must be in [1e-6, 1e6]")
        if not positive and abs(val) > 1e6:
            raise ValueError(f"{name} elements must be within [-1e6, 1e6]")
        out.append(val)
    return (out[0], out[1], out[2])
