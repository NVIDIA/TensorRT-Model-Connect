# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-device DepthPro metric-geometry bundle."""

import json

from .support import describe
from tensorrt_model_connect.model_support import ModelMetadata

IMAGE_SIDE = 1536
PATCH_SIDE = 384
PATCH_STRIDE = 16
GRID_SIDE = PATCH_SIDE // PATCH_STRIDE
HIDDEN = 1024
HEADS = 16
LAYERS = 24
TAPS = (11, 5)

# Topology-changing fields. Properties omitted by the checkpoint retain these
# Transformers defaults. The tensor reader validates all mapped dimensions.
_DINO = {
    "model_type": "dinov2",
    "image_size": PATCH_SIDE,
    "patch_size": PATCH_STRIDE,
    "hidden_size": HIDDEN,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_channels": 3,
    "layer_norm_eps": 1e-6,
    "qkv_bias": True,
    "mlp_ratio": 4,
    "hidden_act": "gelu",
    "use_swiglu_ffn": False,
    "use_mask_token": False,
}
# These profile fields differ from implicit Transformers defaults or are
# required to identify the nested DINOv2 configuration.
_REQUIRED_DINO = (
    "model_type",
    "image_size",
    "patch_size",
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "use_mask_token",
)
_DEPTH = {
    "patch_size": PATCH_SIDE,
    "fusion_hidden_size": 256,
    "intermediate_feature_dims": [256, 256],
    "intermediate_hook_ids": list(TAPS),
    "merge_padding_value": 3,
    "num_fov_head_layers": 2,
    "scaled_images_feature_dims": [1024, 1024, 512],
    "scaled_images_overlap_ratios": [0.0, 0.5, 0.25],
    "scaled_images_ratios": [0.25, 0.5, 1.0],
    "use_batch_norm_in_fusion_residual": False,
    "use_bias_in_fusion_residual": True,
    "use_fov_model": True,
}
_PROCESSOR = {
    "do_normalize": True,
    "do_rescale": True,
    "do_resize": True,
    "resample": 2,
    "rescale_factor": 1 / 255,
    "size": {"height": IMAGE_SIDE, "width": IMAGE_SIDE},
}


def _matches(actual, expected):
    if isinstance(expected, float):
        return type(actual) in (int, float) and actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches(value, wanted) for value, wanted in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _matches(actual[key], value) for key, value in expected.items()
        )
    return actual == expected


def _check_values(values, expected, scope, *, required=()):
    if not isinstance(values, dict):
        raise ValueError(f"DepthPro requires an object for {scope}")
    for name, value in expected.items():
        if name in required and name not in values:
            raise ValueError(f"DepthPro requires {scope}.{name}")
        if not _matches(values.get(name, value), value):
            raise ValueError(f"DepthPro requires {scope}.{name} = {value!r}")


def _validate_config(config, processor):
    if (
        not isinstance(config, dict)
        or describe(ModelMetadata(config=config, model_index={})) is None
    ):
        raise ValueError("DepthPro requires a DepthProForDepthEstimation configuration")
    _check_values(config, _DEPTH, "config", required=("use_fov_model",))
    for tower in ("patch_model_config", "image_model_config", "fov_model_config"):
        _check_values(config.get(tower), _DINO, tower, required=_REQUIRED_DINO)
    _check_values(processor, _PROCESSOR, "preprocessor")
    for name in ("image_mean", "image_std"):
        if not any(_matches(processor.get(name, 0.5), value) for value in (0.5, [0.5] * 3)):
            raise ValueError(f"DepthPro expects {name} = 0.5 in each RGB channel")


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate DepthPro configuration key: {name}")
        result[name] = value
    return result


def _load_config(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def build(request, writer):
    """Serialize the canonical inverse-depth and field-of-view graph."""
    if request.task != "image_to_metric_geometry" or request.backend != "trt":
        raise ValueError("DepthPro supports image_to_metric_geometry with backend=trt")
    if (
        request.precision not in ("fp16", "fp32")
        or request.quantization not in (None, "none")
        or request.fp32_layers
    ):
        raise ValueError("DepthPro supports unquantized fp16 or fp32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("DepthPro requires batch size 1 on one device")
    if request.image_width not in (None, IMAGE_SIDE) or request.image_height not in (
        None,
        IMAGE_SIDE,
    ):
        raise ValueError(f"DepthPro uses a {IMAGE_SIDE}-square network input")
    if (
        request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("DepthPro accepts a single image without sequence, cache or video options")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("depth_pro does not support max_prefill_tokens")
    if request.dynamic_kv_cache:
        raise NotImplementedError("depth_pro does not support dynamic_kv_cache")
    if request.graph_transform is not None:
        raise ValueError("DepthPro does not support graph transforms")

    config = _load_config(request.model_dir / "config.json")
    processor = _load_config(request.model_dir / "preprocessor_config.json")
    _validate_config(config, processor)

    from .graph import build_plan

    plan = build_plan(request.model_dir, verbose=request.verbose, precision=request.precision)
    writer.set_header(family="depth_pro", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
