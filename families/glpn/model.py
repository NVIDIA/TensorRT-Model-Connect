# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP32 TensorRT encoder for the pretrained GLPN-KITTI checkpoint."""

import json
from pathlib import Path

import numpy as np

TASK = "image_to_spatial_features"
CHANNELS = (64, 128, 320, 512)
DEPTHS = (3, 8, 27, 3)
HEADS = (1, 2, 5, 8)
PATCHES = (7, 3, 3, 3)
STRIDES = (4, 2, 2, 2)
REDUCTIONS = (8, 4, 2, 1)
OUTPUT_STRIDES = (4, 8, 16, 32)
PREFIX = "glpn.encoder."
# Transformers GLPN constructs torch.nn.LayerNorm without passing the JSON epsilon.
LAYER_NORM_EPSILON = 1e-5


def stage_shapes(height, width):
    for size in (height, width):
        if type(size) is not int or not 32 <= size <= 1024 or size % 32:
            raise ValueError("GLPN engine dimensions must each be a multiple of 32 in [32, 1024]")
    return tuple(
        (1, channels, height // stride, width // stride)
        for channels, stride in zip(CHANNELS, OUTPUT_STRIDES, strict=True)
    )


def encoder_weight_shapes():
    shapes = {}

    def affine(name, *shape):
        shapes[PREFIX + name + ".weight"] = shape
        shapes[PREFIX + name + ".bias"] = (shape[0],)

    channels_in = 3
    for stage, (channels, blocks, patch, reduction) in enumerate(
        zip(CHANNELS, DEPTHS, PATCHES, REDUCTIONS, strict=True)
    ):
        stem = f"patch_embeddings.{stage}"
        affine(stem + ".proj", channels, channels_in, patch, patch)
        affine(stem + ".layer_norm", channels)
        channels_in = channels
        for block in range(blocks):
            prefix = f"block.{stage}.{block}."
            attn = prefix + "attention.self."
            for name in ("query", "key", "value"):
                affine(attn + name, channels, channels)
            if reduction > 1:
                affine(attn + "sr", channels, channels, reduction, reduction)
                affine(attn + "layer_norm", channels)
            affine(prefix + "attention.output.dense", channels, channels)
            affine(prefix + "layer_norm_1", channels)
            affine(prefix + "layer_norm_2", channels)
            affine(prefix + "mlp.dense1", 4 * channels, channels)
            affine(prefix + "mlp.dwconv.dwconv", 4 * channels, 1, 3, 3)
            affine(prefix + "mlp.dense2", channels, 4 * channels)
        affine(f"layer_norm.{stage}", channels)
    return shapes


def read_json(path):
    def unique_object(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate configuration key: {key}")
            result[key] = value
        return result

    config = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(config, dict):
        raise ValueError("GLPN configuration must be a JSON object")
    return config


def validate_config(root):
    config = read_json(root / "config.json")
    processor = read_json(root / "preprocessor_config.json")
    expected = {
        "model_type": "glpn",
        "architectures": ["GLPNForDepthEstimation"],
        "num_channels": 3,
        "num_encoder_blocks": 4,
        "hidden_sizes": list(CHANNELS),
        "depths": list(DEPTHS),
        "num_attention_heads": list(HEADS),
        "patch_sizes": list(PATCHES),
        "strides": list(STRIDES),
        "sr_ratios": list(REDUCTIONS),
        "mlp_ratios": [4] * 4,
        "hidden_act": "gelu",
    }
    # The pinned reference defaults for widths and depths describe a smaller encoder.
    required = {"model_type", "architectures", "hidden_sizes", "depths"}
    for name, value in expected.items():
        actual = config.get(name, None if name in required else value)
        if type(actual) is not type(value) or actual != value or (
            isinstance(value, list)
            and any(type(a) is not type(b) for a, b in zip(actual, value, strict=True))
        ):
            raise ValueError(f"GLPN checkpoint has unsupported {name}")
    if (
        processor.get("do_resize", True) is not True
        or processor.get("do_rescale", True) is not True
        or type(processor.get("size_divisor", 32)) is not int
        or processor.get("size_divisor", 32) != 32
        or type(processor.get("resample", 2)) is not int
        or processor.get("resample", 2) != 2
        or processor.get("rescale_factor", 1 / 255) != 1 / 255
    ):
        raise ValueError("GLPN requires bilinear rounding to a multiple of 32 and 1/255 rescaling")


def load_weights(path):
    from packaging.version import Version
    import torch

    version = Version(torch.__version__)
    # GHSA-63cw-57p8-fm3p and GHSA-v32g-mr63-3j83 affect the weights-only loader.
    if version < Version("2.10") or Version("2.14.dev0") <= version < Version("2.15"):
        raise RuntimeError(
            "GLPN requires a patched PyTorch release (2.10 through 2.13, or 2.15 or newer) "
            "to load binary checkpoint weights"
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    shapes = encoder_weight_shapes()
    if not isinstance(state, dict):
        raise ValueError("GLPN checkpoint must contain a state dictionary")
    encoder_names = {key for key in state if isinstance(key, str) and key.startswith(PREFIX)}
    if encoder_names != shapes.keys():
        raise ValueError("GLPN checkpoint encoder tensor names do not match the expected topology")
    weights = {}
    for name, shape in shapes.items():
        tensor = state[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.layout != torch.strided
            or tensor.dtype != torch.float32
            or tuple(tensor.shape) != shape
        ):
            raise ValueError(f"GLPN tensor {name} must be FP32 with shape {shape}")
        values = tensor.detach().contiguous().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"GLPN tensor {name} contains nonfinite weights")
        weights[name.removeprefix(PREFIX)] = values
    return weights


def build(request, writer):
    if (request.task, request.backend, request.precision) != (TASK, "trt", "fp32"):
        raise ValueError("GLPN requires the FP32 TensorRT spatial-feature task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("glpn does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("glpn does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.max_sequence_length is not None
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("GLPN expects one image on one GPU without language or quantization options")

    height = 224 if request.image_height is None else request.image_height
    width = 224 if request.image_width is None else request.image_width
    shapes = stage_shapes(height, width)
    root = Path(request.model_dir)
    validate_config(root)
    weights = load_weights(root / "pytorch_model.bin")
    from .network import build_plan

    plan = build_plan(weights, height, width, shapes, verbose=request.verbose)
    writer.set_header(family="glpn", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
