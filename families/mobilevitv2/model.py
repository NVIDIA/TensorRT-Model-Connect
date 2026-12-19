# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MobileViTv2 convolution, separable attention, and classifier topology."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def resolve(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "mobilevitv2" or cfg.get("architectures") not in (
        ["MobileViTv2ForImageClassification"],
        ["MobileViTV2ForImageClassification"],
    ):
        raise ValueError("mobilevitv2 requires a MobileViTv2 classifier checkpoint")
    if cfg.get("output_stride", 32) != 32 or cfg.get("patch_size", 2) != 2:
        raise NotImplementedError("mobilevitv2 supports output stride 32 and 2x2 patches")
    if cfg.get("hidden_act", "swish") not in ("swish", "silu") or cfg.get("num_channels", 3) != 3:
        raise NotImplementedError("mobilevitv2 supports RGB classifiers with SiLU activations")
    size = int(cfg.get("image_size", 256))
    if size < 64 or size % 64:
        raise ValueError("mobilevitv2 image dimensions must cover complete patches in every stage")
    eps = float(cfg.get("layer_norm_eps", 1e-5))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("mobilevitv2 group normalization epsilon must be positive and finite")
    blocks = cfg.get("n_attn_blocks", [2, 4, 3])
    if len(blocks) != 3 or any(not isinstance(n, int) or n < 1 for n in blocks):
        raise ValueError("mobilevitv2 requires three nonempty attention stages")
    crop = processor.get("crop_size", {})
    if crop != {"height": size, "width": size}:
        raise NotImplementedError("mobilevitv2 processor crop must match the model resolution")
    edge = int(processor.get("size", {}).get("shortest_edge", 0))
    if edge < size:
        raise ValueError("mobilevitv2 processor resize must cover the center crop")
    if not all(
        processor.get(key, True)
        for key in ("do_center_crop", "do_resize", "do_rescale", "do_flip_channel_order")
    ):
        raise NotImplementedError(
            "mobilevitv2 requires resize, center crop, rescaling, and BGR channels"
        )
    if (
        processor.get("do_normalize", False)
        or processor.get("resample", 2) != 2
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "mobilevitv2 requires bilinear resize and unnormalized 1/255 pixels"
        )
    return dict(cfg, image_size=size, layer_norm_eps=eps, n_attn_blocks=blocks), {
        "input_image_h": size,
        "input_image_w": size,
        "shortest_edge": edge,
        "image_mean": [0.0] * 3,
        "image_std": [1.0] * 3,
        "resample": 2,
    }


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)

    def constant(values, shape=None):
        values = np.asarray(values, dtype=np.float32)
        if shape is not None:
            values = values.reshape(shape)
        return network.add_constant(values.shape, np.ascontiguousarray(values)).get_output(0)

    def element(left, right, operation):
        return network.add_elementwise(left, right, operation).get_output(0)

    def add(left, right):
        return element(left, right, trt.ElementWiseOperation.SUM)

    def silu(source):
        gate = network.add_activation(source, trt.ActivationType.SIGMOID).get_output(0)
        return element(source, gate, trt.ElementWiseOperation.PROD)

    def conv(source, prefix, *, stride=1, depthwise=False, normalize=True, activate=True):
        weight = np.asarray(weights[prefix + ".convolution.weight"], dtype=np.float32)
        bias = weights.get(prefix + ".convolution.bias")
        if normalize:
            norm = prefix + ".normalization"
            scale = weights[norm + ".weight"] / np.sqrt(weights[norm + ".running_var"] + 1e-5)
            original_bias = np.zeros(weight.shape[0], dtype=np.float32) if bias is None else bias
            bias = weights[norm + ".bias"] + scale * (
                original_bias - weights[norm + ".running_mean"]
            )
            weight = np.ascontiguousarray(weight * scale[:, None, None, None])
        layer = network.add_convolution_nd(
            source,
            int(weight.shape[0]),
            tuple(weight.shape[-2:]),
            trt.Weights(np.ascontiguousarray(weight)),
            trt.Weights(np.ascontiguousarray(bias)) if bias is not None else trt.Weights(),
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = tuple((int(k) - 1) // 2 for k in weight.shape[-2:])
        layer.num_groups = int(weight.shape[0]) if depthwise else 1
        result = layer.get_output(0)
        return silu(result) if activate else result

    def inverted(source, prefix, stride):
        hidden = conv(source, prefix + ".expand_1x1")
        hidden = conv(hidden, prefix + ".conv_3x3", stride=stride, depthwise=True)
        hidden = conv(hidden, prefix + ".reduce_1x1", activate=False)
        return add(source, hidden) if stride == 1 and source.shape[1] == hidden.shape[1] else hidden

    def group_norm(source, prefix):
        # One GroupNorm group covers channels AND both unfolded spatial axes.
        axes = (1 << 1) | (1 << 2) | (1 << 3)
        mean = network.add_reduce(source, trt.ReduceOperation.AVG, axes, True).get_output(0)
        centered = element(source, mean, trt.ElementWiseOperation.SUB)
        square = element(centered, centered, trt.ElementWiseOperation.PROD)
        variance = network.add_reduce(square, trt.ReduceOperation.AVG, axes, True).get_output(0)
        eps = constant(cfg["layer_norm_eps"], (1, 1, 1, 1))
        deviation = network.add_unary(add(variance, eps), trt.UnaryOperation.SQRT).get_output(0)
        result = element(centered, deviation, trt.ElementWiseOperation.DIV)
        result = element(
            result,
            constant(weights[prefix + ".weight"], (1, -1, 1, 1)),
            trt.ElementWiseOperation.PROD,
        )
        return add(result, constant(weights[prefix + ".bias"], (1, -1, 1, 1)))

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def attention(source, prefix):
        _, channels, pixels, patches = map(int, source.shape)
        qkv = conv(source, prefix + ".qkv_proj", normalize=False, activate=False)

        def part(offset, width):
            return network.add_slice(
                qkv, (0, offset, 0, 0), (1, width, pixels, patches), (1, 1, 1, 1)
            ).get_output(0)

        query, key, value = part(0, 1), part(1, channels), part(1 + channels, channels)
        probability = network.add_softmax(query)
        probability.axes = 1 << 3
        weighted = element(key, probability.get_output(0), trt.ElementWiseOperation.PROD)
        context = network.add_reduce(weighted, trt.ReduceOperation.SUM, 1 << 3, True).get_output(0)
        rectified = network.add_activation(value, trt.ActivationType.RELU).get_output(0)
        mixed = element(rectified, context, trt.ElementWiseOperation.PROD)
        return conv(mixed, prefix + ".out_proj", normalize=False, activate=False)

    size = cfg["image_size"]
    hidden = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    hidden = conv(hidden, "mobilevitv2.conv_stem", stride=2)
    hidden = inverted(hidden, "mobilevitv2.encoder.layer.0.layer.0", 1)
    hidden = inverted(hidden, "mobilevitv2.encoder.layer.1.layer.0", 2)
    hidden = inverted(hidden, "mobilevitv2.encoder.layer.1.layer.1", 1)
    for stage, depth in enumerate(cfg["n_attn_blocks"], start=2):
        prefix = f"mobilevitv2.encoder.layer.{stage}"
        hidden = inverted(hidden, prefix + ".downsampling_layer", 2)
        hidden = conv(hidden, prefix + ".conv_kxk", depthwise=True)
        hidden = conv(hidden, prefix + ".conv_1x1", normalize=False, activate=False)
        _, channels, height, width = map(int, hidden.shape)
        if height % 2 or width % 2:
            raise ValueError("mobilevitv2 feature map must contain complete 2x2 patches")
        patches = shuffle(hidden, (1, channels, height // 2, 2, width // 2, 2), (0, 1, 3, 5, 2, 4))
        patches = shuffle(patches, (1, channels, 4, height * width // 4))
        actual = {
            int(key.split(".")[6])
            for key in weights
            if key.startswith(prefix + ".transformer.layer.")
        }
        if actual != set(range(depth)):
            raise ValueError("mobilevitv2 attention depth disagrees with checkpoint")
        for index in range(depth):
            layer = f"{prefix}.transformer.layer.{index}"
            patches = add(
                patches,
                attention(group_norm(patches, layer + ".layernorm_before"), layer + ".attention"),
            )
            inner = conv(
                group_norm(patches, layer + ".layernorm_after"),
                layer + ".ffn.conv1",
                normalize=False,
            )
            patches = add(
                patches, conv(inner, layer + ".ffn.conv2", normalize=False, activate=False)
            )
        patches = group_norm(patches, prefix + ".layernorm")
        hidden = shuffle(patches, (1, channels, 2, 2, height // 2, width // 2), (0, 1, 4, 2, 5, 3))
        hidden = shuffle(hidden, (1, channels, height, width))
        hidden = conv(hidden, prefix + ".conv_projection", activate=False)
    pooled = network.add_reduce(
        hidden, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), False
    ).get_output(0)
    matrix = constant(weights["classifier.weight"])
    logits = network.add_matrix_multiply(
        pooled, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    logits = add(logits, constant(weights["classifier.bias"], (1, -1)))
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("mobilevitv2 engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_class_scores" or request.backend != "trt":
        raise ValueError("mobilevitv2 supports image_to_class_scores on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("mobilevitv2 supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("mobilevitv2 supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mobilevitv2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mobilevitv2 does not support max_prefill_tokens")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.max_sequence_length is not None
    ):
        raise NotImplementedError("mobilevitv2 does not support language or video build options")
    cfg, runtime = resolve(request.model_dir)
    if any(
        value is not None and value != cfg["image_size"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("mobilevitv2 uses the checkpoint processor resolution")
    import torch

    values = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {name: value.float().numpy() for name, value in values.items()}
    classes = weights["classifier.weight"].shape[0]
    labels = cfg.get("id2label", {})
    if set(labels) != {str(i) for i in range(classes)}:
        raise ValueError("mobilevitv2 labels must cover every classifier output")
    runtime.update(
        num_classes=classes, labels=[labels[str(i)] for i in range(classes)], vocabulary_id=""
    )
    writer.set_header(family="mobilevitv2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json("runtime.json", runtime)
