# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Swin backbone, adaptive pyramid pooling, and UperNet feature pyramid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt

from . import graph as g
from .quantization import calibrate_upernet, configure_fp8_build
from .swin import build_swin


def validate_config(config):
    backbone = config.get("backbone_config")
    if (config.get("model_type") != "upernet" or not isinstance(backbone, dict)
            or backbone.get("model_type") != "swin"):
        raise ValueError("upernet requires a Swin backbone")
    if backbone.get("use_absolute_embeddings", False) or backbone.get("hidden_act") != "gelu":
        raise NotImplementedError("upernet requires relative-position Swin and exact GELU")
    if backbone.get("out_features") != ["stage1", "stage2", "stage3", "stage4"]:
        raise NotImplementedError("upernet requires all four Swin stage outputs")
    if len(backbone.get("depths", [])) != 4 or len(backbone.get("num_heads", [])) != 4:
        raise ValueError("upernet requires four backbone stages")
    if any(type(value) is not int or value <= 0 for value in backbone["depths"] + backbone["num_heads"]):
        raise ValueError("upernet stage geometry must contain positive integers")
    if config.get("pool_scales") != [1, 2, 3, 6]:
        raise NotImplementedError("upernet requires the checkpoint pyramid pooling scales")
    if not config.get("id2label") or len(config["id2label"]) < 2:
        raise ValueError("upernet requires semantic class labels")
    return backbone


def adaptive_bins(length, count):
    """PyTorch adaptive average pooling uses overlapping floor/ceil bins."""
    if length <= 0 or count <= 0:
        raise ValueError("upernet pooling dimensions must be positive")
    return [(index * length // count, ((index + 1) * length + count - 1) // count)
            for index in range(count)]


def adaptive_average(network, source, count):
    channels, height, width = map(int, source.shape[1:])
    rows = []
    for top, bottom in adaptive_bins(height, count):
        columns = []
        for left, right in adaptive_bins(width, count):
            tile = network.add_slice(source, (0, 0, top, left),
                (1, channels, bottom - top, right - left), (1, 1, 1, 1)).get_output(0)
            columns.append(network.add_reduce(tile, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), True).get_output(0))
        rows.append(g.concat(network, columns, axis=3))
    return g.concat(network, rows, axis=2)


def conv_module(network, source, weights, prefix, padding=0, dtype=np.float32, quant=None):
    if quant is not None and quant.should_quantize(prefix + ".conv"):
        hidden = quant.convolution(network, source, prefix + ".conv", padding=(padding, padding))
    else:
        hidden = g.add_conv2d(network, source, weights[prefix + ".conv.weight"],
                              padding=(padding, padding), dtype=dtype)
    # Keep the checkpoint BatchNorm inference equation explicit. TensorRT
    # owns any fusion with the preceding convolution and following ReLU.
    width = int(hidden.shape[1])
    shape = (1, width, 1, 1)
    hidden = network.add_elementwise(hidden,
        g.add_constant(network, shape, weights[prefix + ".batch_norm.running_mean"], dtype=dtype),
        trt.ElementWiseOperation.SUB).get_output(0)
    denominator = np.sqrt(weights[prefix + ".batch_norm.running_var"] + np.float32(1e-5))
    hidden = network.add_elementwise(hidden, g.add_constant(network, shape, denominator, dtype=dtype),
        trt.ElementWiseOperation.DIV).get_output(0)
    hidden = network.add_elementwise(hidden,
        g.add_constant(network, shape, weights[prefix + ".batch_norm.weight"], dtype=dtype),
        trt.ElementWiseOperation.PROD).get_output(0)
    return g.add_relu(network, g.add_sum(network, hidden,
        g.add_constant(network, shape, weights[prefix + ".batch_norm.bias"], dtype=dtype)))


def decode(network, features, weights, config, dtype=np.float32, quant=None):
    laterals = [conv_module(network, feature, weights, f"decode_head.lateral_convs.{index}", dtype=dtype,
                            quant=quant)
                for index, feature in enumerate(features[:-1])]
    top = features[-1]
    size = tuple(map(int, top.shape[2:]))
    pooled = [top]
    for index, count in enumerate(config["pool_scales"]):
        hidden = adaptive_average(network, top, count)
        hidden = conv_module(network, hidden, weights, f"decode_head.psp_modules.{index}.1", dtype=dtype)
        pooled.append(g.add_resize_bilinear(network, hidden, size))
    laterals.append(conv_module(network, g.concat(network, pooled, axis=1), weights,
                                "decode_head.bottleneck", padding=1, dtype=dtype, quant=quant))
    for index in range(len(laterals) - 1, 0, -1):
        size = tuple(map(int, laterals[index - 1].shape[2:]))
        laterals[index - 1] = g.add_sum(network, laterals[index - 1],
                                      g.add_resize_bilinear(network, laterals[index], size))
    outputs = [conv_module(network, feature, weights, f"decode_head.fpn_convs.{index}", padding=1,
                           dtype=dtype, quant=quant)
               for index, feature in enumerate(laterals[:-1])]
    outputs.append(laterals[-1])
    size = tuple(map(int, outputs[0].shape[2:]))
    outputs = [outputs[0]] + [g.add_resize_bilinear(network, feature, size) for feature in outputs[1:]]
    hidden = conv_module(network, g.concat(network, outputs, axis=1), weights,
                         "decode_head.fpn_bottleneck", padding=1, dtype=dtype, quant=quant)
    return g.add_conv2d(network, hidden, weights["decode_head.classifier.weight"],
                        weights["decode_head.classifier.bias"], dtype=dtype)


# Work type per precision: (TensorRT type, numpy type of the weights).
WORK_TYPES = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def compile_engine(config, weights, height, width, verbose=False, debug=False, precision="fp32",
                   quant=None):
    backbone = dict(validate_config(config))
    backbone["out_indices"] = [1, 2, 3, 4]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    configure_fp8_build(options, quant)
    work, dtype = WORK_TYPES[precision]
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, height, width))
    # The engine I/O stays float32; the graph runs in the work type.
    if work != trt.float32:
        pixels = network.add_cast(pixels, work).get_output(0)
    features = build_swin(network, pixels, weights, backbone, dtype=dtype, quant=quant)
    raw_logits = decode(network, features, weights, config, dtype=dtype, quant=quant)
    logits = g.add_resize_bilinear(network, raw_logits, (height, width))
    if work != trt.float32:
        logits = network.add_cast(logits, trt.float32).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)
    if debug:
        for index, feature in enumerate(features):
            feature.name = f"stage{index + 1}"
            network.mark_output(feature)
        raw_logits.name = "decoder_logits"
        network.mark_output(raw_logits)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("upernet TensorRT graph build failed")
    return bytes(plan)


def preprocessing(config):
    if not all(config.get(key) for key in ("do_resize", "do_rescale", "do_normalize")):
        raise NotImplementedError("upernet requires resize, rescale, and normalization")
    if config.get("resample") != 2 or config.get("rescale_factor") != 1 / 255:
        raise NotImplementedError("upernet requires Pillow bilinear byte image preprocessing")
    height, width = config["size"]["height"], config["size"]["width"]
    if type(height) is not int or type(width) is not int or min(height, width) <= 0:
        raise ValueError("upernet preprocessing dimensions must be positive integers")
    for key in ("image_mean", "image_std"):
        if len(config.get(key, [])) != 3 or not np.isfinite(config[key]).all():
            raise ValueError("upernet preprocessing requires three finite channel values")
    if min(config["image_std"]) <= 0:
        raise ValueError("upernet preprocessing requires positive standard deviations")
    return height, width


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("upernet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("upernet does not support max_prefill_tokens")
    if request.precision not in WORK_TYPES or request.task != "segmentation" or request.backend != "trt":
        raise NotImplementedError("upernet requires FP16 or FP32 and the segmentation Task")
    for field, value, default in (("tensor_parallel_size", request.tensor_parallel_size, 1),
                           ("context_parallel_size", request.context_parallel_size, 1),
                           ("max_batch_size", request.max_batch_size, 1),
                           ("max_sequence_length", request.max_sequence_length, None),
                           ("video_num_frames", request.video_num_frames, None),
                           ("mtp_seq_len", request.mtp_seq_len, None), ("fp32_layers", request.fp32_layers, ())):
        if value != default:
            raise NotImplementedError(f"upernet does not support {field}")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    backbone = validate_config(config)
    processor = json.loads((root / "preprocessor_config.json").read_text())
    height, width = preprocessing(processor)
    patch = backbone.get("patch_size")
    if type(patch) is not int or patch <= 0 or height % patch or width % patch:
        raise ValueError("upernet requires image dimensions divisible by the Swin patch size")
    if request.image_height not in (None, height) or request.image_width not in (None, width):
        raise NotImplementedError("upernet uses the checkpoint preprocessing dimensions")
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {name: source.get_tensor(name) for name in source.keys()
                   if name.startswith(("backbone.", "decode_head."))}
    quant = None
    if request.quantization not in (None, "none"):
        quant = calibrate_upernet(config, weights, height, width, request.quantization,
                                  precision=request.precision)
    writer.set_header(family="upernet", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", compile_engine(config, weights, height, width, request.verbose,
                                                   precision=request.precision, quant=quant))
    runtime = {"height": height, "width": width, "num_classes": len(config["id2label"]),
               "image_mean": processor["image_mean"], "image_std": processor["image_std"]}
    writer.add_json("runtime.json", runtime)
