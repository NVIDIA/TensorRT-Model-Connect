# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and validate LW-DETR object detection checkpoint configuration."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .support import SUPPORTED_ACTIVATIONS, SUPPORTED_SCALE_FACTORS, supports_config

MAX_IMAGE_EDGE = 4096
MAX_HIDDEN_SIZE = 8192
MAX_D_MODEL = 4096
MAX_FFN_DIM = 32768
MAX_NUM_CLASSES = 65536
MAX_ENCODER_TOKENS = 65536
MAX_LAYERS = 256
MAX_GROUP_DETR = 256
MAX_C2F_BLOCKS = 256
MAX_SCALE_FACTORS = 16
MAX_TOPK_QUERIES = 3840
SCORE_THRESHOLD = 0.5
TOP_K = 100


def count_valid_encoder_proposals(spatial_shapes: tuple[tuple[int, int], ...]) -> int:
    """Count unpadded encoder anchor positions strictly inside (0.01, 0.99) in all 4 coords."""
    valid_count = 0
    for level, (height, width) in enumerate(spatial_shapes):
        wh = np.float32(0.05 * (2.0**level))
        if not (0.01 < wh < 0.99):
            continue
        xs = (np.arange(width, dtype=np.float32) + np.float32(0.5)) / np.float32(width)
        ys = (np.arange(height, dtype=np.float32) + np.float32(0.5)) / np.float32(height)
        valid_x = int(np.count_nonzero((xs > 0.01) & (xs < 0.99)))
        valid_y = int(np.count_nonzero((ys > 0.01) & (ys < 0.99)))
        valid_count += valid_x * valid_y
    return valid_count


@dataclass(frozen=True)
class BackboneConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    mlp_dim: int
    hidden_act: str
    layer_norm_eps: float
    pretrain_image_size: int
    patch_size: int
    num_channels: int
    qkv_bias: bool
    use_absolute_position_embeddings: bool
    num_windows: int
    num_windows_side: int
    window_block_indices: tuple[int, ...]
    out_indices: tuple[int, ...]


@dataclass(frozen=True)
class ModelConfig:
    backbone: BackboneConfig
    num_classes: int
    num_queries: int
    group_detr: int
    d_model: int
    projector_scale_factors: tuple[float, ...]
    hidden_expansion: float
    c2f_hidden_channels: int
    c2f_num_blocks: int
    activation_function: str
    batch_norm_eps: float
    decoder_layers: int
    decoder_ffn_dim: int
    decoder_self_attention_heads: int
    decoder_cross_attention_heads: int
    decoder_n_points: int
    decoder_activation_function: str
    attention_bias: bool
    input_height: int
    input_width: int
    image_mean: tuple[float, float, float]
    image_std: tuple[float, float, float]

    @property
    def patch_grid(self) -> tuple[int, int]:
        return (
            self.input_height // self.backbone.patch_size,
            self.input_width // self.backbone.patch_size,
        )

    @property
    def spatial_shapes(self) -> tuple[tuple[int, int], ...]:
        hp, wp = self.patch_grid
        shapes = []
        for scale in self.projector_scale_factors:
            if scale == 1.0:
                shapes.append((hp, wp))
            elif scale == 2.0:
                shapes.append((hp * 2, wp * 2))
            else:
                shapes.append(((hp + 1) // 2, (wp + 1) // 2))
        return tuple(shapes)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"LW-DETR metadata contains duplicate key {key!r}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    raw = path.read_bytes()
    if b"\x00" in raw:
        raise ValueError(f"LW-DETR metadata {path.name} contains a raw NUL byte")
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(parsed, dict):
        raise ValueError(f"LW-DETR metadata {path.name} must be a JSON object")
    return parsed


def _positive_int(mapping, name, default=None, *, upper=2**31 - 1):
    value = mapping[name] if name in mapping else default
    if type(value) is not int or not 1 <= value <= upper:
        raise ValueError(f"LW-DETR requires a positive integer {name}")
    return value


def _nonnegative_int(mapping, name, default=None, *, upper=2**31 - 1):
    value = mapping[name] if name in mapping else default
    if type(value) is not int or not 0 <= value <= upper:
        raise ValueError(f"LW-DETR requires a nonnegative integer {name}")
    return value


def _is_bounded_number(value, *, limit: float) -> bool:
    if type(value) is int:
        return -limit <= value <= limit
    if type(value) is float:
        return math.isfinite(value) and -limit <= value <= limit
    return False


def _positive_float(mapping, name, default=None):
    value = mapping[name] if name in mapping else default
    limit = float(np.finfo(np.float32).max)
    if not _is_bounded_number(value, limit=limit) or value <= 0.0:
        raise ValueError(f"LW-DETR requires a positive finite float {name}")
    stored = float(np.float32(value))
    if not math.isfinite(stored) or stored <= 0.0:
        raise ValueError(f"LW-DETR {name} underflows or overflows float32")
    return stored


def _normalization(mapping, name, default):
    values = mapping[name] if name in mapping else default
    limit = float(np.finfo(np.float32).max)
    if (
        not isinstance(values, list)
        or len(values) != 3
        or any(not _is_bounded_number(value, limit=limit) for value in values)
        or (name == "image_std" and any(value <= 0 for value in values))
    ):
        raise ValueError(f"Invalid LW-DETR {name}")
    with np.errstate(over="ignore", under="ignore"):
        stored = np.asarray(values, dtype=np.float32)
    if not np.isfinite(stored).all() or (name == "image_std" and np.any(stored <= 0)):
        raise ValueError(f"Invalid LW-DETR FP32 {name}")
    return stored


def _resolve_out_indices(backbone: dict, num_layers: int) -> tuple[int, ...]:
    expected_stages = ["stem"] + [f"stage{idx}" for idx in range(1, num_layers + 1)]
    stage_names = backbone.get("stage_names")
    if stage_names is not None and stage_names != expected_stages:
        raise ValueError("LW-DETR backbone stage_names must match stem + stage1..stageN")

    has_indices = "out_indices" in backbone and backbone["out_indices"] is not None
    has_features = "out_features" in backbone and backbone["out_features"] is not None
    if not has_indices and not has_features:
        return (num_layers,)

    indices = None
    if has_indices:
        raw_indices = backbone["out_indices"]
        if not isinstance(raw_indices, list) or not raw_indices:
            raise ValueError("LW-DETR backbone out_indices must be a non-empty list")
        normalized = []
        for idx in raw_indices:
            if type(idx) is not int:
                raise ValueError("LW-DETR backbone out_indices must contain integers")
            if idx < 0:
                idx += num_layers + 1
            if not 0 <= idx <= num_layers:
                raise ValueError("LW-DETR backbone out_indices out of range")
            normalized.append(idx)
        if len(set(normalized)) != len(normalized) or normalized != sorted(normalized):
            raise ValueError("LW-DETR backbone out_indices must be strictly increasing")
        indices = tuple(normalized)

    if has_features:
        raw_features = backbone["out_features"]
        if (
            not isinstance(raw_features, list)
            or not raw_features
            or any(not isinstance(feat, str) or feat not in expected_stages for feat in raw_features)
        ):
            raise ValueError("Invalid LW-DETR backbone out_features")
        feat_indices = tuple(expected_stages.index(feat) for feat in raw_features)
        if len(set(feat_indices)) != len(feat_indices) or list(feat_indices) != sorted(feat_indices):
            raise ValueError("LW-DETR backbone out_features must follow stage_names order")
        if indices is not None and indices != feat_indices:
            raise ValueError("LW-DETR backbone out_indices and out_features disagree")
        indices = feat_indices

    return indices


def _parse_backbone(raw_backbone: dict | None) -> BackboneConfig:
    if raw_backbone is None:
        raw_backbone = {
            "model_type": "lw_detr_vit",
            "image_size": 1024,
            "hidden_size": 192,
            "num_hidden_layers": 10,
            "window_block_indices": [0, 1, 3, 6, 7, 9],
            "out_indices": [2, 4, 5, 9],
        }
    if not isinstance(raw_backbone, dict):
        raise ValueError("LW-DETR backbone_config must be a JSON object")

    hidden_size = _positive_int(raw_backbone, "hidden_size", 768, upper=MAX_HIDDEN_SIZE)
    num_layers = _positive_int(raw_backbone, "num_hidden_layers", 12, upper=MAX_LAYERS)
    num_heads = _positive_int(raw_backbone, "num_attention_heads", 12)
    if hidden_size % num_heads != 0:
        raise ValueError("LW-DETR backbone hidden_size must be divisible by num_attention_heads")

    mlp_ratio = raw_backbone["mlp_ratio"] if "mlp_ratio" in raw_backbone else 4
    if not _is_bounded_number(mlp_ratio, limit=float(MAX_FFN_DIM)) or mlp_ratio <= 0:
        raise ValueError("LW-DETR backbone mlp_ratio must be positive and within bounds")
    raw_mlp_dim = hidden_size * mlp_ratio
    if not math.isfinite(raw_mlp_dim) or not 1.0 <= raw_mlp_dim < float(MAX_FFN_DIM + 1):
        raise ValueError("LW-DETR backbone MLP hidden dimension out of supported range")
    mlp_dim = int(raw_mlp_dim)
    if not 1 <= mlp_dim <= MAX_FFN_DIM:
        raise ValueError("LW-DETR backbone MLP hidden dimension out of supported range")

    hidden_act = raw_backbone["hidden_act"] if "hidden_act" in raw_backbone else "gelu"
    if not isinstance(hidden_act, str) or hidden_act not in SUPPORTED_ACTIVATIONS:
        raise ValueError(f"Unsupported LW-DETR backbone hidden_act: {hidden_act!r}")

    layer_norm_eps = _positive_float(raw_backbone, "layer_norm_eps", 1e-6)
    patch_size = _positive_int(raw_backbone, "patch_size", 16, upper=MAX_IMAGE_EDGE)
    pretrain_image_size = _positive_int(
        raw_backbone, "pretrain_image_size", 224, upper=MAX_IMAGE_EDGE
    )
    if pretrain_image_size % patch_size != 0:
        raise ValueError("LW-DETR pretrain_image_size must be divisible by patch_size")

    num_channels = _positive_int(raw_backbone, "num_channels", 3)
    if num_channels != 3:
        raise ValueError("LW-DETR requires 3-channel RGB input")

    qkv_bias = raw_backbone["qkv_bias"] if "qkv_bias" in raw_backbone else True
    use_abs_pos = (
        raw_backbone["use_absolute_position_embeddings"]
        if "use_absolute_position_embeddings" in raw_backbone
        else True
    )
    if type(qkv_bias) is not bool or type(use_abs_pos) is not bool:
        raise ValueError("LW-DETR backbone boolean flags must be booleans")

    num_windows = _positive_int(raw_backbone, "num_windows", 16)
    num_windows_side = math.isqrt(num_windows)
    if num_windows_side * num_windows_side != num_windows:
        raise ValueError("LW-DETR backbone num_windows must be a perfect square")
    if "num_windows_side" in raw_backbone:
        declared_side = _positive_int(raw_backbone, "num_windows_side")
        if declared_side != num_windows_side:
            raise ValueError("LW-DETR backbone num_windows_side disagrees with num_windows")

    raw_win_indices = (
        raw_backbone["window_block_indices"] if "window_block_indices" in raw_backbone else []
    )
    if not isinstance(raw_win_indices, list) or any(
        type(idx) is not int or not 0 <= idx < num_layers for idx in raw_win_indices
    ):
        raise ValueError("LW-DETR backbone window_block_indices must be valid layer indices")

    out_indices = _resolve_out_indices(raw_backbone, num_layers)
    return BackboneConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        mlp_dim=mlp_dim,
        hidden_act=hidden_act,
        layer_norm_eps=layer_norm_eps,
        pretrain_image_size=pretrain_image_size,
        patch_size=patch_size,
        num_channels=num_channels,
        qkv_bias=qkv_bias,
        use_absolute_position_embeddings=use_abs_pos,
        num_windows=num_windows,
        num_windows_side=num_windows_side,
        window_block_indices=tuple(raw_win_indices),
        out_indices=out_indices,
    )


def _parse_preprocessing(model_dir: Path, backbone: BackboneConfig):
    processor = _read_json(model_dir / "preprocessor_config.json")
    proc_type = processor.get("image_processor_type")
    if proc_type is not None and proc_type not in (
        "DeformableDetrImageProcessor",
        "DeformableDetrImageProcessorFast",
    ):
        raise ValueError(f"Unsupported LW-DETR image_processor_type: {proc_type!r}")
    resample = processor["resample"] if "resample" in processor else 2
    rescale_factor = processor["rescale_factor"] if "rescale_factor" in processor else 1 / 255
    if (
        not all(
            (processor[key] if key in processor else True) is True
            for key in ("do_resize", "do_normalize", "do_rescale")
        )
        or type(resample) is not int
        or resample != 2
        or not _is_bounded_number(rescale_factor, limit=1.0)
        or abs(rescale_factor - (1.0 / 255.0)) > 1e-12
        or processor.get("pad_size") is not None
    ):
        raise ValueError("Expected unpadded, bilinearly resized and normalized RGB input")

    size = processor.get("size")
    if not isinstance(size, dict) or set(size) != {"height", "width"}:
        raise ValueError("LW-DETR processor size requires explicit height and width")
    height = _positive_int(size, "height", upper=MAX_IMAGE_EDGE)
    width = _positive_int(size, "width", upper=MAX_IMAGE_EDGE)
    divisor = backbone.patch_size * backbone.num_windows_side
    if height % divisor != 0 or width % divisor != 0:
        raise ValueError(
            f"LW-DETR input size ({height}x{width}) must be divisible by "
            f"patch_size * num_windows_side ({divisor})"
        )

    mean = _normalization(processor, "image_mean", [0.485, 0.456, 0.406])
    std = _normalization(processor, "image_std", [0.229, 0.224, 0.225])
    with np.errstate(over="ignore", under="ignore"):
        endpoints = (np.asarray([[0.0], [1.0]], dtype=np.float32) - mean) / std
    if not np.isfinite(endpoints).all():
        raise ValueError("LW-DETR input normalization exceeds the float32 range")
    return height, width, tuple(float(v) for v in mean), tuple(float(v) for v in std)


def read_config(model_dir: Path) -> ModelConfig:
    config = _read_json(model_dir / "config.json")
    if not supports_config(config):
        raise ValueError("Expected an LW-DETR object detection checkpoint with lw_detr_vit backbone")

    labels = config.get("id2label")
    if (
        not isinstance(labels, dict)
        or not labels
        or set(labels) != {str(index) for index in range(len(labels))}
        or any(not isinstance(label, str) or not label for label in labels.values())
    ):
        raise ValueError("LW-DETR requires contiguous detection labels")
    num_classes = _positive_int(config, "num_labels", len(labels), upper=MAX_NUM_CLASSES)
    if num_classes != len(labels):
        raise ValueError("LW-DETR num_labels does not match id2label")

    backbone = _parse_backbone(config.get("backbone_config"))
    d_model = _positive_int(config, "d_model", 256, upper=MAX_D_MODEL)
    self_heads = _positive_int(config, "decoder_self_attention_heads", 8)
    cross_heads = _positive_int(config, "decoder_cross_attention_heads", 16)
    if d_model % 4 != 0 or d_model % self_heads != 0 or d_model % cross_heads != 0:
        raise ValueError("Invalid LW-DETR d_model or decoder attention head dimensions")
    if "head_dim" in config and _positive_int(config, "head_dim") != d_model // self_heads:
        raise ValueError("LW-DETR head_dim must match d_model // decoder_self_attention_heads")

    raw_scales = config.get("projector_scale_factors", [])
    if (
        not isinstance(raw_scales, list)
        or not raw_scales
        or len(raw_scales) > MAX_SCALE_FACTORS
        or any(
            type(s) not in (int, float) or s not in SUPPORTED_SCALE_FACTORS
            for s in raw_scales
        )
    ):
        raise ValueError("LW-DETR requires non-empty projector_scale_factors in {0.5, 1.0, 2.0}")
    scale_factors = tuple(float(s) for s in raw_scales)

    if "num_feature_levels" in config:
        if _positive_int(config, "num_feature_levels") != len(scale_factors):
            raise ValueError("LW-DETR num_feature_levels must match projector_scale_factors")
    if "projector_out_channels" in config:
        if _positive_int(config, "projector_out_channels") != d_model:
            raise ValueError("LW-DETR projector_out_channels must match d_model")
    if "projector_in_channels" in config:
        in_channels = config["projector_in_channels"]
        if (
            not isinstance(in_channels, list)
            or not all(type(ch) is int for ch in in_channels)
            or in_channels != [d_model] * len(scale_factors)
        ):
            raise ValueError("LW-DETR projector_in_channels must match [d_model] * num_levels")

    raw_hidden_expansion = config["hidden_expansion"] if "hidden_expansion" in config else 0.5
    if (
        not _is_bounded_number(raw_hidden_expansion, limit=float(MAX_D_MODEL))
        or raw_hidden_expansion <= 0.0
    ):
        raise ValueError("LW-DETR requires a positive finite float hidden_expansion")
    raw_c2f_hidden = d_model * raw_hidden_expansion
    if not math.isfinite(raw_c2f_hidden) or not 1.0 <= raw_c2f_hidden < float(MAX_D_MODEL + 1):
        raise ValueError("LW-DETR C2F hidden channel count out of supported range")
    c2f_hidden_channels = int(raw_c2f_hidden)
    if not 1 <= c2f_hidden_channels <= MAX_D_MODEL:
        raise ValueError("LW-DETR C2F hidden channel count out of supported range")
    hidden_expansion = _positive_float(config, "hidden_expansion", 0.5)
    c2f_num_blocks = _nonnegative_int(config, "c2f_num_blocks", 3, upper=MAX_C2F_BLOCKS)
    projector_bottleneck_params = (
        len(scale_factors) * c2f_num_blocks * 18 * c2f_hidden_channels * c2f_hidden_channels
    )
    if projector_bottleneck_params > 256_000_000:
        raise ValueError("LW-DETR projector bottleneck parameter count exceeds supported budget")
    batch_norm_eps = _positive_float(config, "batch_norm_eps", 1e-5)

    activation_function = (
        config["activation_function"] if "activation_function" in config else "silu"
    )
    decoder_activation_function = (
        config["decoder_activation_function"]
        if "decoder_activation_function" in config
        else "relu"
    )
    if (
        not isinstance(activation_function, str)
        or activation_function not in SUPPORTED_ACTIVATIONS
        or not isinstance(decoder_activation_function, str)
        or decoder_activation_function not in SUPPORTED_ACTIVATIONS
    ):
        raise ValueError("Unsupported LW-DETR activation function")

    attention_bias = config["attention_bias"] if "attention_bias" in config else True
    if type(attention_bias) is not bool:
        raise ValueError("LW-DETR attention_bias must be a boolean")

    if 2.0 in scale_factors:
        divisor = 4 if backbone.hidden_size > 512 else 2
        if backbone.hidden_size % divisor != 0:
            raise ValueError("LW-DETR backbone hidden_size incompatible with 2.0 scale projector")

    num_queries = _positive_int(config, "num_queries", 300, upper=MAX_TOPK_QUERIES)
    group_detr = _positive_int(config, "group_detr", 13, upper=MAX_GROUP_DETR)
    decoder_layers = _positive_int(config, "decoder_layers", 3, upper=MAX_LAYERS)
    decoder_ffn_dim = _positive_int(config, "decoder_ffn_dim", 2048, upper=MAX_FFN_DIM)
    decoder_n_points = _positive_int(config, "decoder_n_points", 4, upper=64)

    input_height, input_width, image_mean, image_std = _parse_preprocessing(model_dir, backbone)

    model_cfg = ModelConfig(
        backbone=backbone,
        num_classes=num_classes,
        num_queries=num_queries,
        group_detr=group_detr,
        d_model=d_model,
        projector_scale_factors=scale_factors,
        hidden_expansion=hidden_expansion,
        c2f_hidden_channels=c2f_hidden_channels,
        c2f_num_blocks=c2f_num_blocks,
        activation_function=activation_function,
        batch_norm_eps=batch_norm_eps,
        decoder_layers=decoder_layers,
        decoder_ffn_dim=decoder_ffn_dim,
        decoder_self_attention_heads=self_heads,
        decoder_cross_attention_heads=cross_heads,
        decoder_n_points=decoder_n_points,
        decoder_activation_function=decoder_activation_function,
        attention_bias=attention_bias,
        input_height=input_height,
        input_width=input_width,
        image_mean=image_mean,
        image_std=image_std,
    )

    total_encoder_tokens = sum(h * w for h, w in model_cfg.spatial_shapes)
    if total_encoder_tokens > MAX_ENCODER_TOKENS:
        raise ValueError(
            f"LW-DETR encoder token count ({total_encoder_tokens}) exceeds limit "
            f"({MAX_ENCODER_TOKENS})"
        )
    valid_encoder_tokens = count_valid_encoder_proposals(model_cfg.spatial_shapes)
    if valid_encoder_tokens != total_encoder_tokens:
        raise ValueError(
            f"LW-DETR feature grid {model_cfg.spatial_shapes} contains invalid border anchors "
            f"({valid_encoder_tokens}/{total_encoder_tokens} valid)"
        )
    if model_cfg.num_queries > total_encoder_tokens:
        raise ValueError(
            f"LW-DETR num_queries ({model_cfg.num_queries}) exceeds encoder anchor count "
            f"({total_encoder_tokens})"
        )
    return model_cfg
