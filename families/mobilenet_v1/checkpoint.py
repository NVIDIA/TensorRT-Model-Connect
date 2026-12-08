# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate MobileNetV1 configuration, preprocessing, and checkpoint weights."""

from __future__ import annotations

import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

STRIDES: tuple[int, ...] = (1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1)
BASE_DEPTH = 32
BILINEAR_RESAMPLE = 2
MAX_IMAGE_EDGE = 4096
MAX_CHANNELS = 16384
MAX_CLASSES = 100000
SUPPORTED_ACTIVATIONS = frozenset({"relu6", "relu"})
SUPPORTED_PROCESSOR_TYPES = frozenset({"MobileNetV1ImageProcessor", "MobileNetV1FeatureExtractor"})
SUPPORTED_PROCESSOR_KEYS = frozenset(
    {
        "crop_size",
        "do_center_crop",
        "do_normalize",
        "do_rescale",
        "do_resize",
        "feature_extractor_type",
        "image_mean",
        "image_processor_type",
        "image_std",
        "resample",
        "rescale_factor",
        "size",
    }
)
DEFAULT_IMAGE_MEAN = (0.5, 0.5, 0.5)
DEFAULT_IMAGE_STD = (0.5, 0.5, 0.5)
DEFAULT_RESCALE_FACTOR = 1.0 / 255.0
DEFAULT_VOCABULARY_ID = "mobilenet_v1"


@dataclass(frozen=True)
class ConvLayerSpec:
    prefix: str
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    groups: int


@dataclass(frozen=True)
class MobileNetV1Config:
    num_channels: int
    image_size: int
    depth_multiplier: float
    min_depth: int
    hidden_act: str
    tf_padding: bool
    layer_norm_eps: float
    num_classes: int
    labels: tuple[str, ...]
    vocabulary_id: str
    input_image_h: int
    input_image_w: int
    do_resize: bool
    resize_shortest_edge: int
    resize_height: int
    resize_width: int
    resample: int
    do_center_crop: bool
    crop_height: int
    crop_width: int
    do_rescale: bool
    rescale_factor: float
    do_normalize: bool
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    def to_runtime_json(self) -> dict[str, Any]:
        return {
            "input_image_h": self.input_image_h,
            "input_image_w": self.input_image_w,
            "do_resize": self.do_resize,
            "resize_shortest_edge": self.resize_shortest_edge,
            "resize_height": self.resize_height,
            "resize_width": self.resize_width,
            "resample": self.resample,
            "do_center_crop": self.do_center_crop,
            "crop_height": self.crop_height,
            "crop_width": self.crop_width,
            "do_rescale": self.do_rescale,
            "rescale_factor": self.rescale_factor,
            "do_normalize": self.do_normalize,
            "image_mean": list(self.image_mean),
            "image_std": list(self.image_std),
            "num_classes": self.num_classes,
            "labels": list(self.labels),
            "vocabulary_id": self.vocabulary_id,
        }


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = value
    return result


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required metadata file is missing: {path}")
    result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(result, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return result


def _get_field(raw: dict[str, Any], key: str, default: Any) -> Any:
    return raw[key] if key in raw else default


def _require_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"Invalid MobileNetV1 {name}: expected bool, got {value!r}")
    return value


def _require_int(value: Any, name: str, *, minimum: int = 1, maximum: int) -> int:
    if type(value) is not int or not (minimum <= value <= maximum):
        raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
    return value


def _require_number(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: float,
    strict_min: bool = False,
) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
    if (strict_min and value <= minimum) or (not strict_min and value < minimum):
        raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
    if value > maximum:
        raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
    return numeric


def _require_rgb_triple(
    value: Any,
    name: str,
    *,
    minimum: float,
    maximum: float,
) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
    min_f32 = float(np.float32(minimum))
    max_f32 = float(np.float32(maximum))
    parsed: list[float] = []
    for item in value:
        numeric = _require_number(item, name, minimum=minimum, maximum=maximum)
        f32 = float(np.float32(numeric))
        if not math.isfinite(f32) or f32 < min_f32 or f32 > max_f32:
            raise ValueError(f"Invalid MobileNetV1 {name}: {value!r}")
        parsed.append(numeric)
    return (parsed[0], parsed[1], parsed[2])


def _parse_labels(config: dict[str, Any]) -> tuple[str, ...]:
    labels_by_id = config.get("id2label")
    if not isinstance(labels_by_id, dict) or not (1 <= len(labels_by_id) <= MAX_CLASSES):
        raise ValueError("Invalid MobileNetV1 id2label")
    count = len(labels_by_id)
    expected_keys = [str(index) for index in range(count)]
    if labels_by_id.keys() != set(expected_keys):
        raise ValueError("Invalid MobileNetV1 id2label: keys must be contiguous decimal indices")
    labels: list[str] = []
    for key in expected_keys:
        label = labels_by_id[key]
        if not isinstance(label, str) or not label:
            raise ValueError(f"Invalid MobileNetV1 id2label entry for {key}")
        labels.append(label)
    if "num_labels" in config:
        num_labels = _require_int(
            config["num_labels"], "num_labels", minimum=1, maximum=MAX_CLASSES
        )
        if num_labels != count:
            raise ValueError("MobileNetV1 num_labels does not match id2label length")
    return tuple(labels)


def _parse_size_dict(raw_size: Any, name: str) -> tuple[int, int, int]:
    if not isinstance(raw_size, dict):
        raise ValueError(f"Invalid MobileNetV1 {name}: {raw_size!r}")
    keys = set(raw_size.keys())
    if keys == {"shortest_edge"}:
        shortest = _require_int(
            raw_size["shortest_edge"], f"{name}.shortest_edge", minimum=1, maximum=MAX_IMAGE_EDGE
        )
        return (shortest, 0, 0)
    if keys == {"height", "width"}:
        height = _require_int(
            raw_size["height"], f"{name}.height", minimum=1, maximum=MAX_IMAGE_EDGE
        )
        width = _require_int(raw_size["width"], f"{name}.width", minimum=1, maximum=MAX_IMAGE_EDGE)
        return (0, height, width)
    raise ValueError(f"Unsupported MobileNetV1 {name}: {raw_size!r}")


def _parse_crop_size(raw_crop: Any) -> tuple[int, int]:
    if not isinstance(raw_crop, dict) or set(raw_crop.keys()) != {"height", "width"}:
        raise ValueError(f"Invalid MobileNetV1 crop_size: {raw_crop!r}")
    height = _require_int(raw_crop["height"], "crop_size.height", minimum=1, maximum=MAX_IMAGE_EDGE)
    width = _require_int(raw_crop["width"], "crop_size.width", minimum=1, maximum=MAX_IMAGE_EDGE)
    return (height, width)


def read_config(model_dir: Path) -> MobileNetV1Config:
    """Read and validate config.json and preprocessor_config.json."""
    model_dir = Path(model_dir)
    config = _read_json_object(model_dir / "config.json")

    if config.get("model_type") != "mobilenet_v1":
        raise ValueError(f"Unsupported MobileNetV1 model_type: {config.get('model_type')!r}")
    architectures = config.get("architectures")
    if (
        not isinstance(architectures, list)
        or not all(isinstance(item, str) for item in architectures)
        or "MobileNetV1ForImageClassification" not in architectures
    ):
        raise ValueError(f"Unsupported MobileNetV1 architectures: {architectures!r}")

    num_channels = _require_int(
        _get_field(config, "num_channels", 3), "num_channels", minimum=3, maximum=3
    )
    image_size = _require_int(
        _get_field(config, "image_size", 224), "image_size", minimum=1, maximum=MAX_IMAGE_EDGE
    )
    depth_multiplier = _require_number(
        _get_field(config, "depth_multiplier", 1.0),
        "depth_multiplier",
        minimum=0.0,
        maximum=16.0,
        strict_min=True,
    )
    min_depth = _require_int(
        _get_field(config, "min_depth", 8), "min_depth", minimum=1, maximum=MAX_CHANNELS
    )
    hidden_act = _get_field(config, "hidden_act", "relu6")
    if type(hidden_act) is not str or hidden_act not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported MobileNetV1 hidden_act: {hidden_act!r}")
    tf_padding = _require_bool(_get_field(config, "tf_padding", True), "tf_padding")
    layer_norm_eps = _require_number(
        _get_field(config, "layer_norm_eps", 0.001),
        "layer_norm_eps",
        minimum=0.0,
        maximum=1.0,
        strict_min=True,
    )
    labels = _parse_labels(config)

    if "_name_or_path" in config:
        vocab_raw = config["_name_or_path"]
        if type(vocab_raw) is not str:
            raise ValueError(f"Invalid MobileNetV1 _name_or_path: {vocab_raw!r}")
        vocabulary_id = vocab_raw or DEFAULT_VOCABULARY_ID
    else:
        vocabulary_id = DEFAULT_VOCABULARY_ID

    processor = _read_json_object(model_dir / "preprocessor_config.json")
    unknown_keys = sorted(set(processor.keys()) - SUPPORTED_PROCESSOR_KEYS)
    if unknown_keys:
        raise ValueError(f"Unsupported MobileNetV1 preprocessor_config keys: {unknown_keys}")
    for key in ("image_processor_type", "feature_extractor_type"):
        if key in processor:
            value = processor[key]
            if type(value) is not str or value not in SUPPORTED_PROCESSOR_TYPES:
                raise ValueError(f"Unsupported MobileNetV1 {key}: {value!r}")

    do_resize = _require_bool(_get_field(processor, "do_resize", True), "do_resize")
    resize_shortest_edge, resize_height, resize_width = _parse_size_dict(
        _get_field(processor, "size", {"shortest_edge": 256}), "size"
    )
    resample = _require_int(
        _get_field(processor, "resample", BILINEAR_RESAMPLE),
        "resample",
        minimum=BILINEAR_RESAMPLE,
        maximum=BILINEAR_RESAMPLE,
    )
    do_center_crop = _require_bool(_get_field(processor, "do_center_crop", True), "do_center_crop")
    crop_height, crop_width = _parse_crop_size(
        _get_field(processor, "crop_size", {"height": 224, "width": 224})
    )
    do_rescale = _require_bool(_get_field(processor, "do_rescale", True), "do_rescale")
    rescale_factor = _require_number(
        _get_field(processor, "rescale_factor", DEFAULT_RESCALE_FACTOR),
        "rescale_factor",
        minimum=0.0,
        maximum=1.0,
        strict_min=True,
    )
    do_normalize = _require_bool(_get_field(processor, "do_normalize", True), "do_normalize")
    image_mean = _require_rgb_triple(
        _get_field(processor, "image_mean", list(DEFAULT_IMAGE_MEAN)),
        "image_mean",
        minimum=-10.0,
        maximum=10.0,
    )
    image_std = _require_rgb_triple(
        _get_field(processor, "image_std", list(DEFAULT_IMAGE_STD)),
        "image_std",
        minimum=1e-6,
        maximum=10.0,
    )

    if do_center_crop:
        input_image_h, input_image_w = crop_height, crop_width
    elif do_resize and resize_height > 0 and resize_width > 0:
        input_image_h, input_image_w = resize_height, resize_width
    else:
        raise ValueError(
            "MobileNetV1 requires fixed engine input dimensions via do_center_crop=True "
            "or explicit resize height/width"
        )

    # Verify rescaled and normalized extremes remain finite and nonzero in float32.
    if do_rescale:
        factor_f32 = float(np.float32(rescale_factor))
        max_pixel = float(np.float32(255.0 * rescale_factor))
        if (
            not math.isfinite(factor_f32)
            or factor_f32 <= 0.0
            or not math.isfinite(max_pixel)
            or max_pixel <= 0.0
        ):
            raise ValueError("MobileNetV1 rescale_factor underflows or overflows float32 pixels")
    else:
        max_pixel = 255.0
    if do_normalize:
        for mean, std in zip(image_mean, image_std, strict=True):
            mean_f32 = np.float32(mean)
            std_f32 = np.float32(std)
            for sample in (np.float32(0.0), np.float32(max_pixel)):
                normalized = float((sample - mean_f32) / std_f32)
                if not math.isfinite(normalized):
                    raise ValueError("MobileNetV1 normalization produces nonfinite float32 pixels")

    cfg = MobileNetV1Config(
        num_channels=num_channels,
        image_size=image_size,
        depth_multiplier=depth_multiplier,
        min_depth=min_depth,
        hidden_act=hidden_act,
        tf_padding=tf_padding,
        layer_norm_eps=layer_norm_eps,
        num_classes=len(labels),
        labels=labels,
        vocabulary_id=vocabulary_id,
        input_image_h=input_image_h,
        input_image_w=input_image_w,
        do_resize=do_resize,
        resize_shortest_edge=resize_shortest_edge,
        resize_height=resize_height,
        resize_width=resize_width,
        resample=resample,
        do_center_crop=do_center_crop,
        crop_height=crop_height,
        crop_width=crop_width,
        do_rescale=do_rescale,
        rescale_factor=rescale_factor,
        do_normalize=do_normalize,
        image_mean=image_mean,
        image_std=image_std,
    )
    # Validate that the channel schedule stays within bounds.
    compute_conv_specs(cfg)
    return cfg


def compute_conv_specs(cfg: MobileNetV1Config) -> tuple[ConvLayerSpec, ...]:
    """Compute the 27 Conv2d+BatchNorm2d layer specs matching MobileNetV1Model.

    Adapted from Transformers v5.2.0 modeling_mobilenet_v1.py (Apache-2.0); see NOTICE.
    """
    depth = BASE_DEPTH
    out_channels = max(int(depth * cfg.depth_multiplier), cfg.min_depth)
    if not (1 <= out_channels <= MAX_CHANNELS):
        raise ValueError(f"Unsupported MobileNetV1 stem channels: {out_channels}")

    specs: list[ConvLayerSpec] = [
        ConvLayerSpec(
            prefix="mobilenet_v1.conv_stem",
            in_channels=cfg.num_channels,
            out_channels=out_channels,
            kernel_size=3,
            stride=2,
            groups=1,
        )
    ]

    for block_index, stride in enumerate(STRIDES):
        in_channels = out_channels
        if stride == 2 or block_index == 0:
            depth *= 2
            out_channels = max(int(depth * cfg.depth_multiplier), cfg.min_depth)
            if not (1 <= out_channels <= MAX_CHANNELS):
                raise ValueError(f"Unsupported MobileNetV1 block channels: {out_channels}")
        specs.append(
            ConvLayerSpec(
                prefix=f"mobilenet_v1.layer.{2 * block_index}",
                in_channels=in_channels,
                out_channels=in_channels,
                kernel_size=3,
                stride=stride,
                groups=in_channels,
            )
        )
        specs.append(
            ConvLayerSpec(
                prefix=f"mobilenet_v1.layer.{2 * block_index + 1}",
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                stride=1,
                groups=1,
            )
        )
    return tuple(specs)


def expected_weight_shapes(cfg: MobileNetV1Config) -> dict[str, tuple[int, ...]]:
    """Return expected shapes of all floating-point tensors for the MobileNetV1 layout."""
    specs = compute_conv_specs(cfg)
    shapes: dict[str, tuple[int, ...]] = {}
    for spec in specs:
        shapes[f"{spec.prefix}.convolution.weight"] = (
            spec.out_channels,
            spec.in_channels // spec.groups,
            spec.kernel_size,
            spec.kernel_size,
        )
        for suffix in ("weight", "bias", "running_mean", "running_var"):
            shapes[f"{spec.prefix}.normalization.{suffix}"] = (spec.out_channels,)
    last_channels = specs[-1].out_channels
    shapes["classifier.weight"] = (cfg.num_classes, last_channels)
    shapes["classifier.bias"] = (cfg.num_classes,)
    return shapes


def fold_batch_norm(
    conv_weight: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    running_mean: np.ndarray,
    running_var: np.ndarray,
    eps: float,
    *,
    prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold eval-mode BatchNorm2d into Conv2d weights and bias in float64."""
    var_f64 = running_var.astype(np.float64)
    if np.any(var_f64 < 0.0):
        raise ValueError(f"Negative BatchNorm running_var in {prefix}")
    denom = np.sqrt(var_f64 + float(eps))
    if not np.all(np.isfinite(denom)) or np.any(denom <= 0.0):
        raise ValueError(f"Invalid BatchNorm variance denominator in {prefix}")
    scale = gamma.astype(np.float64) / denom
    folded_weight = (conv_weight.astype(np.float64) * scale[:, None, None, None]).astype(np.float32)
    folded_bias = (beta.astype(np.float64) - running_mean.astype(np.float64) * scale).astype(
        np.float32
    )
    if not (np.isfinite(folded_weight).all() and np.isfinite(folded_bias).all()):
        raise ValueError(f"Folded BatchNorm parameters are nonfinite in {prefix}")
    return np.ascontiguousarray(folded_weight), np.ascontiguousarray(folded_bias)


def _require_safe_torch_version(version_str: str) -> None:
    """Require PyTorch >= 2.10.0 (final) before loading .bin files with weights_only=True."""
    base = version_str.split("+", 1)[0]
    raw_tokens = base.split(".")
    if len(raw_tokens) < 2:
        raise RuntimeError(f"Unrecognized PyTorch version for .bin loading: {version_str!r}")
    parts: list[int] = []
    prerelease = False
    for index, token in enumerate(raw_tokens[:3]):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        if not digits:
            raise RuntimeError(f"Unrecognized PyTorch version for .bin loading: {version_str!r}")
        suffix = token[len(digits) :]
        if suffix:
            if any(tag in suffix.lower() for tag in ("a", "b", "rc", "dev")):
                prerelease = True
            elif not suffix.lower().startswith("post"):
                raise RuntimeError(
                    f"Unrecognized PyTorch version suffix for .bin loading: {version_str!r}"
                )
        parts.append(int(digits))
        if suffix and index < 2:
            break
    if any(
        any(tag in extra.lower() for tag in ("a", "b", "rc", "dev")) for extra in raw_tokens[3:]
    ):
        prerelease = True
    while len(parts) < 3:
        parts.append(0)
    if (parts[0], parts[1], parts[2], not prerelease) < (2, 10, 0, True):
        raise RuntimeError(
            f"Loading pytorch_model.bin requires PyTorch >= 2.10.0 (found {version_str}); "
            "upgrade PyTorch or convert the checkpoint to model.safetensors"
        )


def _preflight_bin_size(bin_path: Path, expected: dict[str, tuple[int, ...]]) -> None:
    """Bound .bin archive size and uncompressed entries before calling torch.load."""
    expected_bytes = sum(math.prod(shape) * 4 for shape in expected.values())
    max_bytes = max(expected_bytes * 2 + 1_048_576, 4_194_304)
    file_size = bin_path.stat().st_size
    if file_size > max_bytes:
        raise ValueError(
            f"MobileNetV1 pytorch_model.bin size ({file_size} B) exceeds expected bound ({max_bytes} B)"
        )
    if zipfile.is_zipfile(bin_path):
        with zipfile.ZipFile(bin_path, "r") as archive:
            total_uncompressed = sum(info.file_size for info in archive.infolist())
        if total_uncompressed > max_bytes:
            raise ValueError(
                f"MobileNetV1 pytorch_model.bin uncompressed size ({total_uncompressed} B) "
                f"exceeds expected bound ({max_bytes} B)"
            )


def _read_raw_tensors(
    model_dir: Path, expected: dict[str, tuple[int, ...]], optional_batches: set[str]
) -> dict[str, np.ndarray]:
    safetensors_path = model_dir / "model.safetensors"
    bin_path = model_dir / "pytorch_model.bin"

    if safetensors_path.is_file():
        from safetensors import safe_open

        with safe_open(safetensors_path, framework="numpy") as checkpoint:
            keys = set(checkpoint.keys())
            extra = keys - expected.keys() - optional_batches
            missing = expected.keys() - keys
            if missing or extra:
                raise ValueError(
                    f"MobileNetV1 checkpoint tensor names mismatch: missing={sorted(missing)[:4]}, "
                    f"extra={sorted(extra)[:4]}"
                )
            for name in sorted(keys & optional_batches):
                info = checkpoint.get_slice(name)
                if tuple(info.get_shape()) != () or info.get_dtype() not in ("I64", "I32"):
                    raise ValueError(f"Invalid MobileNetV1 buffer tensor: {name}")
            for name, shape in expected.items():
                info = checkpoint.get_slice(name)
                if tuple(info.get_shape()) != shape or info.get_dtype() != "F32":
                    raise ValueError(f"Invalid MobileNetV1 tensor shape or dtype: {name}")
            return {name: checkpoint.get_tensor(name) for name in expected}

    if bin_path.is_file():
        import torch

        _require_safe_torch_version(torch.__version__)
        _preflight_bin_size(bin_path, expected)
        state = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError("MobileNetV1 pytorch_model.bin must contain a state dict")
        keys = set(state.keys())
        extra = keys - expected.keys() - optional_batches
        missing = expected.keys() - keys
        if missing or extra:
            raise ValueError(
                f"MobileNetV1 checkpoint tensor names mismatch: missing={sorted(missing)[:4]}, "
                f"extra={sorted(extra)[:4]}"
            )
        for name in sorted(keys & optional_batches):
            tensor = state[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tuple(tensor.shape) != ()
                or tensor.dtype not in (torch.int64, torch.int32)
            ):
                raise ValueError(f"Invalid MobileNetV1 buffer tensor: {name}")
        for name, shape in expected.items():
            tensor = state[name]
            if (
                not isinstance(tensor, torch.Tensor)
                or tuple(tensor.shape) != shape
                or tensor.dtype != torch.float32
            ):
                raise ValueError(f"Invalid MobileNetV1 tensor shape or dtype: {name}")
        return {name: state[name].detach().cpu().numpy().copy() for name in expected}

    raise FileNotFoundError(
        f"MobileNetV1 checkpoint weights missing in {model_dir} "
        "(expected model.safetensors or pytorch_model.bin)"
    )


def load_folded_weights(
    model_dir: Path, cfg: MobileNetV1Config
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Validate checkpoint tensors and return float64-folded conv+BN and classifier weights."""
    model_dir = Path(model_dir)
    specs = compute_conv_specs(cfg)
    expected = expected_weight_shapes(cfg)
    optional_batches = {f"{spec.prefix}.normalization.num_batches_tracked" for spec in specs}
    raw = _read_raw_tensors(model_dir, expected, optional_batches)

    for name, array in raw.items():
        if not np.isfinite(array).all():
            raise ValueError(f"MobileNetV1 tensor has nonfinite values: {name}")

    folded: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for spec in specs:
        p = spec.prefix
        folded[p] = fold_batch_norm(
            raw[f"{p}.convolution.weight"],
            raw[f"{p}.normalization.weight"],
            raw[f"{p}.normalization.bias"],
            raw[f"{p}.normalization.running_mean"],
            raw[f"{p}.normalization.running_var"],
            cfg.layer_norm_eps,
            prefix=p,
        )
    folded["classifier"] = (
        np.ascontiguousarray(raw["classifier.weight"], dtype=np.float32),
        np.ascontiguousarray(raw["classifier.bias"], dtype=np.float32),
    )
    return folded
