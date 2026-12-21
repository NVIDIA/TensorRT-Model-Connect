# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CvT classifier graph, including depthwise Q/K/V and native head semantics."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root):
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "cvt" or cfg.get("architectures") != ["CvtForImageClassification"]:
        raise ValueError("cvt requires a CvtForImageClassification checkpoint")
    stages = int(cfg.get("num_stages", 3))
    if stages != 3 or cfg.get("cls_token") != [False, False, True]:
        raise NotImplementedError("cvt supports three stages with a final class token")
    defaults = {
        "kernel_qkv": [3] * stages,
        "stride_q": [1] * stages,
        "qkv_projection_method": ["dw_bn"] * stages,
    }
    for key, value in defaults.items():
        cfg.setdefault(key, value)
    for key in (
        "embed_dim",
        "depth",
        "num_heads",
        "kernel_qkv",
        "stride_q",
        "stride_kv",
        "patch_sizes",
        "patch_stride",
        "patch_padding",
        "padding_q",
        "padding_kv",
        "qkv_projection_method",
        "mlp_ratio",
        "qkv_bias",
    ):
        if len(cfg[key]) != stages:
            raise ValueError(f"cvt requires one {key} entry per stage")
    if cfg["qkv_projection_method"] != ["dw_bn"] * stages or cfg["stride_q"] != [1] * stages:
        raise NotImplementedError("cvt supports depthwise Q/K/V with unit query stride")
    for width, heads, depth in zip(cfg["embed_dim"], cfg["num_heads"], cfg["depth"]):
        if min(width, heads, depth) <= 0 or width % heads:
            raise ValueError("cvt stage dimensions must be positive with complete attention heads")
    if cfg.get("num_channels", 3) != 3:
        raise ValueError("cvt requires RGB images")
    size = processor["size"]
    if isinstance(size, dict):
        size = size.get("shortest_edge")
    if not isinstance(size, int) or not 0 < size < 384:
        raise NotImplementedError("cvt supports ConvNeXT-style center cropping below 384 pixels")
    crop_pct = float(processor.get("crop_pct", 224 / 256))
    if not math.isfinite(crop_pct) or not 0 < crop_pct <= 1:
        raise ValueError("cvt crop_pct must be in (0, 1]")
    if (
        processor.get("resample", 3) != 3
        or not processor.get("do_resize", True)
        or not processor.get("do_normalize", True)
    ):
        raise NotImplementedError("cvt requires bicubic resize and normalization")
    if not processor.get("do_rescale", True) or not math.isclose(
        processor.get("rescale_factor", 1 / 255), 1 / 255
    ):
        raise NotImplementedError("cvt requires 1/255 pixel rescaling")
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("cvt requires finite RGB means and positive deviations")
    return cfg, {
        "input_image_h": size,
        "input_image_w": size,
        "shortest_edge": int(size / crop_pct),
        "image_mean": mean,
        "image_std": std,
        "resample": 3,
    }


def build_engine(weights, cfg, size, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    hidden = network.add_input("pixel_values", trt.float32, (1, 3, size, size))

    def linear(source, name):
        return g.add_linear(network, source, weights[name + ".weight"], weights.get(name + ".bias"))

    def norm(source, name):
        # Upstream CvT instantiates nn.LayerNorm without passing config.layer_norm_eps.
        return g.add_layer_norm(
            network, source, weights[name + ".weight"], weights[name + ".bias"], 1e-5
        )

    def conv(source, name, stride, padding, *, batch_norm=None):
        weight = np.asarray(weights[name + ".weight"], dtype=np.float32)
        bias = weights.get(name + ".bias")
        groups = 1
        if batch_norm:
            variance = weights[batch_norm + ".running_var"]
            factor = weights[batch_norm + ".weight"] / np.sqrt(variance + 1e-5)
            weight = np.ascontiguousarray(weight * factor[:, None, None, None])
            bias = np.ascontiguousarray(
                weights[batch_norm + ".bias"] - factor * weights[batch_norm + ".running_mean"]
            )
            groups = int(weight.shape[0])
        layer = network.add_convolution_nd(
            source,
            int(weight.shape[0]),
            tuple(weight.shape[-2:]),
            trt.Weights(np.ascontiguousarray(weight)),
            trt.Weights(np.ascontiguousarray(bias)) if bias is not None else trt.Weights(),
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return layer.get_output(0)

    def rows(source):
        _, channels, height, width = source.shape
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (channels, height * width)
        shuffle.second_transpose = (1, 0)
        return shuffle.get_output(0)

    def image(source, height, width):
        shuffle = network.add_shuffle(source)
        shuffle.first_transpose = (1, 0)
        shuffle.reshape_dims = (1, int(source.shape[-1]), height, width)
        return shuffle.get_output(0)

    def prepend(cls, patches):
        concat = network.add_concatenation([cls, patches])
        concat.axis = 0
        return concat.get_output(0)

    for stage in range(3):
        prefix = f"cvt.encoder.stages.{stage}"
        embedding = f"{prefix}.embedding.convolution_embeddings"
        hidden = conv(
            hidden,
            embedding + ".projection",
            cfg["patch_stride"][stage],
            cfg["patch_padding"][stage],
        )
        height, width = map(int, hidden.shape[-2:])
        hidden = norm(rows(hidden), embedding + ".normalization")
        channels = cfg["embed_dim"][stage]
        has_cls = cfg["cls_token"][stage]
        if has_cls:
            hidden = prepend(
                g.add_constant(network, (1, channels), weights[prefix + ".cls_token"]), hidden
            )
        for index in range(cfg["depth"][stage]):
            layer = f"{prefix}.layers.{index}"
            normalized = norm(hidden, layer + ".layernorm_before")
            if has_cls:
                cls = network.add_slice(normalized, (0, 0), (1, channels), (1, 1)).get_output(0)
                patches = network.add_slice(
                    normalized, (1, 0), (height * width, channels), (1, 1)
                ).get_output(0)
            else:
                patches = normalized
            spatial = image(patches, height, width)
            projected = []
            for kind in ("query", "key", "value"):
                projection = f"{layer}.attention.attention.convolution_projection_{kind}.convolution_projection"
                stride = cfg["stride_q"][stage] if kind == "query" else cfg["stride_kv"][stage]
                padding = cfg["padding_q"][stage] if kind == "query" else cfg["padding_kv"][stage]
                value = rows(
                    conv(
                        spatial,
                        projection + ".convolution",
                        stride,
                        padding,
                        batch_norm=projection + ".normalization",
                    )
                )
                if has_cls:
                    value = prepend(cls, value)
                projected.append(linear(value, f"{layer}.attention.attention.projection_{kind}"))
            attention = g.add_attention(
                network,
                *projected,
                num_heads=cfg["num_heads"][stage],
                head_dim=channels // cfg["num_heads"][stage],
            )
            hidden = g.add_sum(
                network, hidden, linear(attention, layer + ".attention.output.dense")
            )
            inner = g.add_gelu(
                network,
                linear(norm(hidden, layer + ".layernorm_after"), layer + ".intermediate.dense"),
            )
            hidden = g.add_sum(network, hidden, linear(inner, layer + ".output.dense"))
        if not has_cls:
            hidden = image(hidden, height, width)
    cls = network.add_slice(hidden, (0, 0), (1, channels), (1, 1)).get_output(0)
    logits = linear(norm(cls, "layernorm"), "classifier")
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("cvt engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_class_scores" or request.backend != "trt":
        raise ValueError("cvt supports image_to_class_scores on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("cvt supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("cvt supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cvt does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("cvt does not support max_prefill_tokens")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.max_sequence_length is not None
    ):
        raise NotImplementedError("cvt does not support language or video build options")
    root = Path(request.model_dir)
    cfg, runtime = resolve(root)
    if any(
        value is not None and value != runtime["input_image_h"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("cvt uses the checkpoint processor's image resolution")
    from safetensors.numpy import load_file

    weights = load_file(str(root / "model.safetensors"))
    labels = cfg.get("id2label", {})
    classes = weights["classifier.weight"].shape[0]
    if len(labels) != classes or set(labels) != {str(i) for i in range(classes)}:
        raise ValueError("cvt class labels must cover every classifier output")
    runtime.update(
        num_classes=classes, labels=[labels[str(i)] for i in range(classes)], vocabulary_id=""
    )
    writer.set_header(family="cvt", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan", build_engine(weights, cfg, runtime["input_image_h"], verbose=request.verbose)
    )
    writer.add_json("runtime.json", runtime)
