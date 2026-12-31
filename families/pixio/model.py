# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pixio's eight class tokens, pre-norm encoder, and final normalized rows.

Precision: fp16 (the default) runs the 32 encoder layers and the final layer
norm in float16; the patch embedding, the class-token and position tables, the
layer-norm statistics and the engine I/O stay float32. fp32 runs every layer in
float32 with TF32 off.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# Work type of the encoder layers per precision: TensorRT type and numpy type of the weights.
_WORK_TYPES = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def resolve(directory: Path, weights: dict) -> dict:
    config = json.loads((directory / "config.json").read_text())
    if config.get("model_type") != "pixio" or config.get("architectures") != ["PixioModel"]:
        raise ValueError("pixio requires a PixioModel checkpoint")
    if config.get("hidden_act", "gelu") != "gelu" or not config.get("qkv_bias", True):
        raise NotImplementedError("pixio requires exact GELU and biased QKV")
    width = int(config["hidden_size"])
    size, patch = int(config["image_size"]), int(config["patch_size"])
    heads, layers = int(config["num_attention_heads"]), int(config["num_hidden_layers"])
    classes = int(config["n_cls_tokens"])
    inner = int(width * float(config.get("mlp_ratio", 4)))
    if min(width, size, patch, heads, layers, classes, inner) <= 0 or width % heads or size % patch:
        raise ValueError("pixio geometry must be positive and divisible into heads and patches")
    grid = size // patch
    required = {
        "embeddings.cls_token": (1, classes, width),
        "embeddings.position_embeddings": (1, grid * grid + classes, width),
        "embeddings.patch_embeddings.projection.weight": (width, 3, patch, patch),
        "embeddings.patch_embeddings.projection.bias": (width,),
        "layernorm.weight": (width,), "layernorm.bias": (width,),
    }
    for index in range(layers):
        base = f"encoder.layer.{index}"
        for name in ("norm1", "norm2"):
            required[f"{base}.{name}.weight"] = (width,)
            required[f"{base}.{name}.bias"] = (width,)
        projections = {f"attention.attention.{name}": (width, width)
                       for name in ("query", "key", "value")}
        projections.update({"attention.output.dense": (width, width),
                            "mlp.fc1": (inner, width), "mlp.fc2": (width, inner)})
        for name, shape in projections.items():
            required[f"{base}.{name}.weight"] = shape
            required[f"{base}.{name}.bias"] = (shape[0],)
    for name, shape in required.items():
        if name not in weights or tuple(weights[name].shape) != shape:
            raise ValueError(f"pixio tensor {name} must have shape {shape}")
    preprocessor = json.loads((directory / "preprocessor_config.json").read_text())
    if (preprocessor.get("do_center_crop", False) or not preprocessor.get("do_resize", True)
            or not preprocessor.get("do_normalize", True) or not preprocessor.get("do_rescale", True)
            or preprocessor.get("rescale_factor", 1 / 255) != 1 / 255
            or preprocessor.get("resample", 3) != 3):
        raise NotImplementedError("pixio requires bicubic square resize and RGB normalization")
    if preprocessor.get("size") != {"height": size, "width": size}:
        raise ValueError("pixio processor size must match the trained position grid")
    mean, std = preprocessor["image_mean"], preprocessor["image_std"]
    if len(mean) != 3 or len(std) != 3 or not np.isfinite([*mean, *std]).all() or min(std) <= 0:
        raise ValueError("pixio image statistics must contain three finite channels and positive deviations")
    return {"width": width, "size": size, "patch": patch, "grid": grid, "heads": heads,
            "layers": layers, "classes": classes, "eps": float(config.get("layer_norm_eps", 1e-6)),
            "mean": mean, "std": std}


def build_engine(weights, cfg, *, verbose=False, precision="fp32"):
    if precision not in _WORK_TYPES:
        raise NotImplementedError(f"pixio builds fp16 or fp32, not {precision}")
    work, np_work = _WORK_TYPES[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_config = builder.create_builder_config()
    build_config.builder_optimization_level = 3
    build_config.clear_flag(trt.BuilderFlag.TF32)
    width, grid, classes = cfg["width"], cfg["grid"], cfg["classes"]
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, cfg["size"], cfg["size"]))
    patches = g.add_conv2d(network, pixels,
        weights["embeddings.patch_embeddings.projection.weight"],
        weights["embeddings.patch_embeddings.projection.bias"], stride=(cfg["patch"], cfg["patch"]))
    flatten = network.add_shuffle(patches)
    flatten.reshape_dims = (width, grid * grid)
    flatten.second_transpose = (1, 0)
    tokens = g.add_constant(network, (classes, width), weights["embeddings.cls_token"])
    concatenated = network.add_concatenation([tokens, flatten.get_output(0)])
    concatenated.axis = 0
    hidden = g.add_sum(network, concatenated.get_output(0), g.add_constant(
        network, (grid * grid + classes, width), weights["embeddings.position_embeddings"]))
    if work != trt.float32:
        hidden = network.add_cast(hidden, work).get_output(0)

    def norm(value, name):
        return g.add_layer_norm(network, value, weights[name + ".weight"],
                                weights[name + ".bias"], cfg["eps"])

    def linear(value, name):
        return g.add_linear(network, value, weights[name + ".weight"], weights[name + ".bias"],
                            dtype=np_work)

    for index in range(cfg["layers"]):
        base = f"encoder.layer.{index}"
        normalized = norm(hidden, base + ".norm1")
        q, k, v = [linear(normalized, base + ".attention.attention." + name)
                   for name in ("query", "key", "value")]
        attended = g.add_attention(network, q, k, v, num_heads=cfg["heads"],
                                   head_dim=width // cfg["heads"])
        hidden = g.add_sum(network, hidden, linear(attended, base + ".attention.output.dense"))
        intermediate = g.add_gelu(network, linear(norm(hidden, base + ".norm2"), base + ".mlp.fc1"),
                                  dtype=np_work)
        hidden = g.add_sum(network, hidden, linear(intermediate, base + ".mlp.fc2"))
    hidden = norm(hidden, "layernorm")
    if work != trt.float32:
        hidden = network.add_cast(hidden, trt.float32).get_output(0)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, build_config)
    if plan is None:
        raise RuntimeError("pixio engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_token_and_pooled_features":
        raise ValueError("pixio supports image_to_token_and_pooled_features")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pixio does not support dynamic_kv_cache")
    precision = str(request.precision).lower()
    if request.backend != "trt" or precision not in _WORK_TYPES:
        raise NotImplementedError("pixio builds backend=trt and precision fp16 or fp32")
    if request.max_batch_size != 1 or request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise NotImplementedError("pixio builds one image on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("pixio builds an unquantized fp16 or fp32 graph")
    if request.max_sequence_length is not None or request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise NotImplementedError("pixio accepts one image without text or video")
    directory = Path(request.model_dir)
    from safetensors.numpy import load_file

    weights = load_file(str(directory / "model.safetensors"))
    cfg = resolve(directory, weights)
    if request.image_height not in (None, cfg["size"]) or request.image_width not in (None, cfg["size"]):
        raise NotImplementedError("pixio builds the trained image grid")
    writer.set_header(family="pixio", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=bool(request.verbose),
                                                 precision=precision))
    writer.add_json("runtime.json", {"input_image_h": cfg["size"], "input_image_w": cfg["size"],
        "image_mean": cfg["mean"], "image_std": cfg["std"], "resample": 3,
        "patch_size": cfg["patch"], "grid": cfg["grid"], "hidden_size": cfg["width"],
        "class_tokens": cfg["classes"]})
