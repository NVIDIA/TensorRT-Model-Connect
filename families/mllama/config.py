# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mllama checkpoint configuration as the transformers 5.2.0 reference resolves it.

Every dimension the family graphs depend on is read from ``config.json`` and
checked; a value the graphs do not implement is rejected, never ignored. The
image processor and the cross-attention mask follow ``MllamaImageProcessor``
and ``MllamaProcessor`` of the same release.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

_BILINEAR = 2
# Pillow and torch's ``nn.LayerNorm`` default; layernorm_pre/post use it.
TORCH_LAYER_NORM_EPS = 1e-5


def _read_json(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Mllama {path.name} must be a JSON object")
    return document


def _positive(document: dict, name: str, owner: str) -> int:
    value = document.get(name)
    if type(value) is not int or value <= 0:
        raise ValueError(f"Mllama {owner} {name} must be a positive integer")
    return value


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Mllama {name} must be a number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Mllama {name} must be finite and positive")
    return value


def _token_ids(value, name: str) -> tuple[int, ...]:
    values = value if isinstance(value, list) else [value]
    if not values or any(type(item) is not int or item < 0 for item in values):
        raise ValueError(f"Mllama {name} must be a non-negative id or a list of them")
    return tuple(values)


def supported_aspect_ratios(max_num_tiles: int) -> list[tuple[int, int]]:
    """``get_all_supported_aspect_ratios``: (rows, columns) tile grids, in reference order."""
    return [(a, b) for a in range(1, max_num_tiles + 1) for b in range(1, max_num_tiles + 1)
            if a * b <= max_num_tiles]


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_global_layers: int
    attention_heads: int
    image_size: int
    patch_size: int
    max_num_tiles: int
    norm_eps: float
    intermediate_layers_indices: tuple[int, ...]
    vision_output_dim: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.attention_heads

    @property
    def grid(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        """Patches per tile plus the class token."""
        return self.grid * self.grid + 1

    @property
    def padded_patches(self) -> int:
        """Per-tile rows after the reference pads them to a multiple of eight."""
        return self.num_patches + (8 - self.num_patches % 8) % 8

    @property
    def max_aspect_ratio_id(self) -> int:
        return len(supported_aspect_ratios(self.max_num_tiles))

    @property
    def num_vision_tokens(self) -> int:
        """Cross-attention keys: every tile's patches and class token."""
        return self.max_num_tiles * self.num_patches


@dataclass(frozen=True)
class Llama3Rope:
    theta: float
    factor: float
    low_freq_factor: float
    high_freq_factor: float
    original_max_position_embeddings: int


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope: Llama3Rope
    cross_attention_layers: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def self_attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.num_hidden_layers) if i not in self.cross_attention_layers)

    @property
    def embedding_rows(self) -> int:
        """The reference embedding table holds eight rows past the vocabulary (the image token)."""
        return self.vocab_size + 8


@dataclass(frozen=True)
class ImageProcessing:
    """MllamaImageProcessor: aspect-preserving bilinear resize onto a tile canvas, pad, tile."""

    tile_size: int
    max_image_tiles: int
    rescale_factor: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


@dataclass(frozen=True)
class ModelConfig:
    raw: dict
    vision: VisionConfig
    text: TextConfig
    image_token_id: int

    @classmethod
    def from_dir(cls, model_dir: Path) -> "ModelConfig":
        return cls.from_dict(_read_json(Path(model_dir) / "config.json"))

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelConfig":
        if not isinstance(raw, dict) or raw.get("model_type") != "mllama":
            raise ValueError("expected an mllama checkpoint configuration")
        if raw.get("quantization_config"):
            raise ValueError("Mllama requires an unquantized checkpoint")
        text, vision = _text(raw), _vision(raw)
        image = raw.get("image_token_index", raw.get("image_token_id"))
        if type(image) is not int or not text.vocab_size <= image < text.embedding_rows:
            raise ValueError("Mllama image token must be one of the embedding rows past the vocabulary")
        return cls(raw=raw, vision=vision, text=text, image_token_id=image)


def _vision(raw: dict) -> VisionConfig:
    vision = raw.get("vision_config")
    if not isinstance(vision, dict) or vision.get("model_type", "mllama_vision_model") != "mllama_vision_model":
        raise ValueError("Mllama requires an mllama_vision_model vision_config")
    if vision.get("hidden_act", "gelu") != "gelu":
        raise ValueError("Mllama vision MLP requires exact (erf) GELU")
    if vision.get("num_channels", 3) != 3:
        raise ValueError("Mllama vision tower must take RGB images")
    names = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_global_layers",
             "attention_heads", "image_size", "patch_size", "max_num_tiles", "vision_output_dim")
    values = {name: _positive(vision, name, "vision") for name in names}
    if values["hidden_size"] % values["attention_heads"]:
        raise ValueError("Mllama vision heads must divide the vision width")
    if values["image_size"] % values["patch_size"]:
        raise ValueError("Mllama vision patches must tile the image")
    ratios = vision.get("supported_aspect_ratios")
    if ratios is not None and [tuple(r) for r in ratios] != supported_aspect_ratios(values["max_num_tiles"]):
        raise ValueError("Mllama supported_aspect_ratios must be every grid of at most max_num_tiles tiles")
    indices = vision.get("intermediate_layers_indices")
    if (not isinstance(indices, list) or not indices
            or any(type(i) is not int or not 0 <= i < values["num_hidden_layers"] for i in indices)):
        raise ValueError("Mllama intermediate_layers_indices must name local encoder layers")
    if values["vision_output_dim"] != values["hidden_size"] * (len(indices) + 1):
        raise ValueError("Mllama vision_output_dim must be the final and intermediate widths")
    eps = _positive_float(vision.get("norm_eps", 1e-5), "vision norm_eps")
    return VisionConfig(**values, norm_eps=eps, intermediate_layers_indices=tuple(indices))


def _rope(text: dict) -> Llama3Rope:
    rope = text.get("rope_parameters")
    if rope is None:
        rope = dict(text.get("rope_scaling") or {})
        rope.setdefault("rope_theta", text.get("rope_theta"))
    if not isinstance(rope, dict) or rope.get("rope_type", rope.get("type")) != "llama3":
        raise ValueError("Mllama text model requires llama3 RoPE scaling")
    allowed = {"rope_type", "type", "rope_theta", "factor", "low_freq_factor", "high_freq_factor",
               "original_max_position_embeddings"}
    if set(rope) - allowed:
        raise ValueError(f"Mllama RoPE has unsupported parameters {sorted(set(rope) - allowed)}")
    original = rope.get("original_max_position_embeddings")
    if type(original) is not int or original <= 0:
        raise ValueError("Mllama llama3 RoPE requires original_max_position_embeddings")
    low = _positive_float(rope.get("low_freq_factor"), "low_freq_factor")
    high = _positive_float(rope.get("high_freq_factor"), "high_freq_factor")
    if high <= low:
        raise ValueError("Mllama llama3 RoPE requires high_freq_factor above low_freq_factor")
    return Llama3Rope(theta=_positive_float(rope.get("rope_theta"), "rope_theta"),
                      factor=_positive_float(rope.get("factor"), "rope factor"),
                      low_freq_factor=low, high_freq_factor=high,
                      original_max_position_embeddings=original)


def _text(raw: dict) -> TextConfig:
    text = raw.get("text_config")
    if not isinstance(text, dict) or text.get("model_type", "mllama_text_model") != "mllama_text_model":
        raise ValueError("Mllama requires an mllama_text_model text_config")
    if text.get("hidden_act", "silu") != "silu":
        raise ValueError("Mllama text MLP requires SiLU gating")
    if text.get("tie_word_embeddings", False):
        raise ValueError("Mllama requires an untied language-model head")
    names = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
             "num_key_value_heads", "vocab_size", "max_position_embeddings")
    values = {name: _positive(text, name, "text") for name in names}
    if values["hidden_size"] % values["num_attention_heads"]:
        raise ValueError("Mllama attention heads must divide the text width")
    if values["num_attention_heads"] % values["num_key_value_heads"]:
        raise ValueError("Mllama attention heads must be divisible by KV heads")
    if (values["hidden_size"] // values["num_attention_heads"]) % 2:
        raise ValueError("Mllama rotary head dimension must be even")
    layers = text.get("cross_attention_layers")
    if (not isinstance(layers, list) or not layers or len(set(layers)) != len(layers)
            or any(type(i) is not int or not 0 <= i < values["num_hidden_layers"] for i in layers)):
        raise ValueError("Mllama cross_attention_layers must name distinct decoder layers")
    eps = _positive_float(text.get("rms_norm_eps", 1e-6), "text rms_norm_eps")
    return TextConfig(**values, rms_norm_eps=eps, rope=_rope(text),
                      cross_attention_layers=tuple(sorted(layers)))


def llama3_inverse_frequencies(text: TextConfig):
    """The reference ``_compute_llama3_parameters`` evaluated with torch in float32."""
    import torch

    rope, dim = text.rope, text.head_dim
    inv_freq = 1.0 / (rope.theta ** (torch.arange(0, dim, 2, dtype=torch.int64).to(dtype=torch.float) / dim))
    old = rope.original_max_position_embeddings
    low_wavelen = old / rope.low_freq_factor
    high_wavelen = old / rope.high_freq_factor
    wavelen = 2 * math.pi / inv_freq
    scaled = torch.where(wavelen > low_wavelen, inv_freq / rope.factor, inv_freq)
    smooth = (old / wavelen - rope.low_freq_factor) / (rope.high_freq_factor - rope.low_freq_factor)
    smoothed = (1 - smooth) * scaled / rope.factor + smooth * scaled
    medium = ~(wavelen < high_wavelen) * ~(wavelen > low_wavelen)
    return torch.where(medium, smoothed, scaled).to(torch.float32).numpy()


def image_processing(model_dir: Path, vision: VisionConfig) -> ImageProcessing:
    """Resolve MllamaImageProcessor; reject a setting the native preprocessing does not implement."""
    legacy = Path(model_dir) / "preprocessor_config.json"
    if legacy.is_file():
        document = _read_json(legacy)
    else:
        document = _read_json(Path(model_dir) / "processor_config.json").get("image_processor")
        if not isinstance(document, dict):
            raise ValueError("Mllama processor_config.json has no image_processor")
    if document.get("image_processor_type", "MllamaImageProcessor") not in (
            "MllamaImageProcessor", "MllamaImageProcessorFast"):
        raise ValueError("Mllama requires the Mllama image processor")
    for flag in ("do_convert_rgb", "do_resize", "do_rescale", "do_normalize", "do_pad"):
        if document.get(flag, True) is not True:
            raise ValueError(f"Mllama preprocessing requires {flag}")
    if document.get("resample", _BILINEAR) != _BILINEAR:
        raise ValueError("Mllama preprocessing is implemented for bilinear resampling only")
    size = document.get("size", {"height": 224, "width": 224})
    if (not isinstance(size, dict) or set(size) != {"height", "width"}
            or size["height"] != vision.image_size or size["width"] != vision.image_size):
        raise ValueError("Mllama preprocessing tiles must be the vision image size")
    if document.get("max_image_tiles", 4) != vision.max_num_tiles:
        raise ValueError("Mllama max_image_tiles must equal the vision max_num_tiles")
    scale = _positive_float(document.get("rescale_factor", 1 / 255), "rescale_factor")
    channels = []
    for name in ("image_mean", "image_std"):
        values = document.get(name)
        if not isinstance(values, list) or len(values) != 3:
            raise ValueError(f"Mllama {name} must list three channels")
        channels.append(tuple(float(value) for value in values))
    if any(value == 0 or not math.isfinite(value) for value in channels[1]):
        raise ValueError("Mllama image_std must be finite and non-zero")
    return ImageProcessing(tile_size=vision.image_size, max_image_tiles=vision.max_num_tiles,
                           rescale_factor=scale, mean=channels[0], std=channels[1])


def eos_token_ids(model_dir: Path, raw: dict) -> tuple[int, ...]:
    """EOS ids that end generation, as the reference generation config resolves them.

    The checkpoint's generation config samples (temperature 0.6, top-p 0.9);
    the native runtime decodes greedily, so only its stop ids are taken.
    """
    path = Path(model_dir) / "generation_config.json"
    generation = _read_json(path) if path.is_file() else {}
    value = generation.get("eos_token_id")
    if value is None:
        value = raw.get("text_config", {}).get("eos_token_id")
    return _token_ids(value, "eos_token_id")
