# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the FP32 VidEoMT single-frame segmentation path."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

LAYERNORM2D_EPS = 1e-6


@dataclass(frozen=True)
class VideomtConfig:
    image_size: int
    patch_size: int
    hidden_size: int
    num_attention_heads: int
    num_hidden_layers: int
    num_queries: int
    num_blocks: int
    num_register_tokens: int
    num_upscale_blocks: int
    mlp_ratio: int
    layer_norm_eps: float
    labels: tuple[str, ...]
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]
    rescale_factor: float

    @property
    def grid_size(self):
        return self.image_size // self.patch_size

    @property
    def num_patches(self):
        return self.grid_size**2

    @property
    def num_prefix_tokens(self):
        return 1 + self.num_register_tokens

    @property
    def mask_size(self):
        return self.grid_size * 2**self.num_upscale_blocks

    @property
    def mlp_hidden_size(self):
        return self.hidden_size * self.mlp_ratio

    @property
    def num_labels(self):
        return len(self.labels)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate checkpoint key: {key}")
        result[key] = value
    return result


def _read(path):
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def _integer(data, name, lower, upper):
    value = data.get(name)
    if type(value) is not int or not lower <= value <= upper:
        raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
    return value


def _finite_float(value, name, minimum, maximum):
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be finite and in [{minimum}, {maximum}]")
    return float(value)


def _channels(processor, name, minimum):
    values = processor.get(name)
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"{name} must contain three channels")
    return tuple(_finite_float(value, name, minimum, 1.0) for value in values)


def _labels(model):
    values = model.get("id2label")
    if not isinstance(values, dict) or not 1 <= len(values) <= 256:
        raise ValueError("id2label must contain between 1 and 256 classes")
    labels = tuple(values.get(str(i)) for i in range(len(values)))
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("id2label must contain nonempty names for contiguous zero-based IDs")
    if len(set(labels)) != len(labels):
        raise ValueError("id2label contains repeated class names")
    return labels


def load(model_dir: Path) -> VideomtConfig:
    model_dir = Path(model_dir)
    model = _read(model_dir / "config.json")
    if model.get("model_type") != "videomt" or model.get("architectures") != [
        "VideomtForUniversalSegmentation"
    ]:
        raise ValueError("expected a VideomtForUniversalSegmentation checkpoint")
    if model.get("dtype") != "float32" or model.get("num_channels") != 3:
        raise ValueError("VidEoMT requires RGB inputs and FP32 weights")
    if model.get("hidden_act") != "gelu" or model.get("use_swiglu_ffn") is not False:
        raise ValueError("VidEoMT requires the GELU MLP")

    size = _integer(model, "image_size", 1, 1024)
    patch = _integer(model, "patch_size", 1, size)
    hidden = _integer(model, "hidden_size", 1, 1536)
    heads = _integer(model, "num_attention_heads", 1, hidden)
    layers = _integer(model, "num_hidden_layers", 1, 32)
    if size % patch or hidden % heads:
        raise ValueError("patch size and attention heads must divide their input dimensions")
    queries = _integer(model, "num_queries", 1, 256)
    registers = _integer(model, "num_register_tokens", 0, 32)
    upscale = _integer(model, "num_upscale_blocks", 0, 4)
    if (size // patch) ** 2 + queries + registers + 1 > 2048:
        raise ValueError("VidEoMT supports at most 2048 attention tokens")
    if size // patch * 2**upscale > 256:
        raise ValueError("VidEoMT supports mask grids up to 256 by 256")

    processor = _read(model_dir / "video_preprocessor_config.json")
    if processor.get("video_processor_type") != "VideomtVideoProcessor" or processor.get(
        "size"
    ) != {"height": size, "width": size}:
        raise ValueError("the VidEoMT video processor must resize to the model's square canvas")
    for name in (
        "default_to_square",
        "do_convert_rgb",
        "do_normalize",
        "do_rescale",
        "do_resize",
    ):
        if processor.get(name) is not True:
            raise ValueError(f"the VidEoMT video processor requires {name}=true")
    if (
        processor.get("resample") != 2
        or processor.get("do_center_crop") is not False
        or processor.get("do_sample_frames", False) is not False
        or processor.get("data_format", "channels_first") != "channels_first"
    ):
        raise ValueError("expected bilinear video preprocessing without cropping or sampling")
    factor = _finite_float(processor.get("rescale_factor"), "rescale_factor", 1e-8, 1.0)
    if not math.isclose(factor, 1.0 / 255.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("expected the VidEoMT uint8 rescale factor 1/255")
    return VideomtConfig(
        image_size=size,
        patch_size=patch,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_hidden_layers=layers,
        num_queries=queries,
        num_blocks=_integer(model, "num_blocks", 1, layers),
        num_register_tokens=registers,
        num_upscale_blocks=upscale,
        mlp_ratio=_integer(model, "mlp_ratio", 1, 8),
        layer_norm_eps=_finite_float(model.get("layer_norm_eps"), "layer_norm_eps", 1e-12, 1.0),
        labels=_labels(model),
        image_mean=_channels(processor, "image_mean", 0.0),
        image_std=_channels(processor, "image_std", 1e-8),
        rescale_factor=factor,
    )
