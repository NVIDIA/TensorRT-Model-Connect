# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LayoutLMv2 ResNeXt/FPN visual features and joint word/layout transformer."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# Graph precision -> NumPy and TensorRT types of the work tensors.
_WORK_TYPES = {"fp16": (np.float16, trt.float16), "fp32": (np.float32, trt.float32)}


def build(request, writer):
    if request.task != "document_words_to_token_features" or request.backend != "trt":
        raise ValueError("LayoutLMv2 requires document_words_to_token_features with backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("layoutlmv2 does not support dynamic_kv_cache")
    if (
        request.precision not in _WORK_TYPES
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.image_height not in (None, 224)
        or request.image_width not in (None, 224)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "LayoutLMv2 supports one fp16 or fp32 document at its 224-pixel visual profile"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("layoutlmv2 does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    cfg = json.loads((directory / "config.json").read_text())
    if (
        cfg["model_type"] != "layoutlmv2"
        or not cfg["fast_qkv"]
        or cfg["hidden_act"] != "gelu"
        or cfg["image_feature_pool_shape"] != [7, 7, 256]
        or not cfg.get("has_relative_attention_bias", True)
        or not cfg.get("has_spatial_attention_bias", True)
    ):
        raise ValueError("Unsupported LayoutLMv2 joint document encoder")
    overrides = cfg.get("detectron2_config_args") or {}
    expected = {
        "MODEL.RESNETS.DEPTH": 101,
        "MODEL.RESNETS.NUM_GROUPS": 32,
        "MODEL.RESNETS.WIDTH_PER_GROUP": 8,
        "MODEL.RESNETS.STRIDE_IN_1X1": False,
        "MODEL.RESNETS.NORM": "FrozenBN",
        "MODEL.FPN.NORM": "",
    }
    if any(key in overrides and overrides[key] != value for key, value in expected.items()):
        raise ValueError("LayoutLMv2 requires the checkpoint's ResNeXt101-32x8d FPN backbone")
    length = request.max_sequence_length or 128
    if not 4 <= length <= cfg["max_position_embeddings"]:
        raise ValueError("Invalid LayoutLMv2 word profile")
    import torch
    from transformers import LayoutLMv2Tokenizer

    tokenizer = LayoutLMv2Tokenizer.from_pretrained(directory)
    state = torch.load(
        directory / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
    )
    weights = {
        name.removeprefix("layoutlmv2."): tensor.float().numpy()
        for name, tensor in state.items()
        if name.startswith("layoutlmv2.")
    }
    work_np, work = _WORK_TYPES[request.precision]
    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    dim = width // heads
    visual = 49
    total = length + visual

    def bucket(distances, bins, maximum):
        half = bins // 2
        exact = half // 2
        magnitude = distances.abs()
        large = (
            exact
            + (
                torch.log(magnitude.float() / exact) / np.log(maximum / exact) * (half - exact)
            ).long()
        )
        return (
            (
                (distances > 0).long() * half
                + torch.where(
                    magnitude < exact,
                    magnitude,
                    torch.minimum(large, torch.full_like(large, half - 1)),
                )
            )
            .numpy()
            .astype(np.int32)
        )

    pos = torch.cat([torch.arange(length), torch.arange(visual)])
    one_d = bucket(
        pos[None, :] - pos[:, None], cfg.get("rel_pos_bins", 32), cfg.get("max_rel_pos", 128)
    )
    spatial_buckets = bucket(
        torch.arange(-1000, 1001), cfg.get("rel_2d_pos_bins", 64), cfg.get("max_rel_2d_pos", 256)
    )
    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)

    keep = []

    def const(value, dtype=work_np):
        value = np.ascontiguousarray(value, dtype=dtype)
        keep.append(value)
        return net.add_constant(value.shape, value).get_output(0)

    def shuf(x, shape=None, perm=None):
        layer = net.add_shuffle(x)
        if perm is not None:
            layer.first_transpose = perm
        if shape is not None:
            layer.reshape_dims = shape
        return layer.get_output(0)

    def op(a, b, kind):
        return net.add_elementwise(a, b, kind).get_output(0)

    def add(a, b):
        return op(a, b, trt.ElementWiseOperation.SUM)

    def mul(a, b):
        return op(a, b, trt.ElementWiseOperation.PROD)

    def cat(values, axis):
        layer = net.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def linear(x, name):
        return g.add_linear(net, x, weights[name + ".weight"], weights.get(name + ".bias"), work_np)

    def norm(x, name):
        return g.add_layer_norm(
            net, x, weights[name + ".weight"], weights[name + ".bias"], cfg["layer_norm_eps"]
        )

    def gather(name, indices):
        return net.add_gather(const(weights[name + ".weight"]), indices, 0).get_output(0)

    def relu(x):
        return net.add_activation(x, trt.ActivationType.RELU).get_output(0)

    def conv(x, name, stride=1, padding=0, groups=1):
        weight = np.ascontiguousarray(weights[name + ".weight"], dtype=work_np)
        bias = weights.get(name + ".bias")
        bias = trt.Weights(work) if bias is None else np.ascontiguousarray(bias, dtype=work_np)
        keep.extend((weight, bias))
        layer = net.add_convolution_nd(x, weight.shape[0], weight.shape[2:], weight, bias)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return layer.get_output(0)

    def frozen_norm(x, name):
        scale = weights[name + ".weight"] / np.sqrt(
            weights[name + ".running_var"] + np.float32(1e-5)
        )
        bias = weights[name + ".bias"] - weights[name + ".running_mean"] * scale
        return add(mul(x, const(scale.reshape(1, -1, 1, 1))), const(bias.reshape(1, -1, 1, 1)))

    def cnn_conv(x, name, stride=1, padding=0, groups=1):
        return frozen_norm(conv(x, name, stride, padding, groups), name + ".norm")

    def heads_view(x):
        return shuf(shuf(x, (1, total, heads, dim)), (1, heads, total, dim), (0, 2, 1, 3))

    def spatial_embeddings(indices, count):
        pieces = []
        for column, name in enumerate(["x", "y", "x", "y", "h", "w"]):
            ids = shuf(
                net.add_slice(indices, (0, column), (count, 1), (1, 1)).get_output(0), (count,)
            )
            pieces.append(gather("embeddings." + name + "_position_embeddings", ids))
        return cat(pieces, 1)

    ids = net.add_input("input_ids", trt.int32, (length,))
    valid = net.add_input("attention_mask", trt.int32, (length,))
    positions = net.add_input("position_ids", trt.int32, (length,))
    boxes = net.add_input("layout_indices", trt.int32, (length, 6))
    pixels = net.add_input("pixel_values", trt.float32, (1, 3, 224, 224))
    rx = net.add_input("relative_x", trt.int32, (total, total))
    ry = net.add_input("relative_y", trt.int32, (total, total))
    text = add(
        gather("embeddings.word_embeddings", ids),
        gather("embeddings.position_embeddings", positions),
    )
    text = norm(
        add(
            add(text, spatial_embeddings(boxes, length)),
            const(weights["embeddings.token_type_embeddings.weight"][:1]),
        ),
        "embeddings.LayerNorm",
    )
    mean = np.asarray(
        overrides.get("MODEL.PIXEL_MEAN", [103.53, 116.28, 123.675]), dtype=np.float32
    ).reshape(1, 3, 1, 1)
    deviation = np.asarray(
        overrides.get("MODEL.PIXEL_STD", [57.375, 57.12, 58.395]), dtype=np.float32
    ).reshape(1, 3, 1, 1)
    image = op(
        op(pixels, const(mean, np.float32), trt.ElementWiseOperation.SUB),
        const(deviation, np.float32),
        trt.ElementWiseOperation.DIV,
    )
    if work != trt.float32:
        image = net.add_cast(image, work).get_output(0)
    prefix = "visual.backbone.bottom_up"
    image = relu(cnn_conv(image, prefix + ".stem.conv1", 2, 3))
    pool = net.add_pooling_nd(image, trt.PoolingType.MAX, (3, 3))
    pool.stride_nd = (2, 2)
    pool.padding_nd = (1, 1)
    image = pool.get_output(0)
    stages = []
    for stage, blocks in enumerate([3, 4, 23, 3], 2):
        for index in range(blocks):
            name = prefix + f".res{stage}.{index}"
            stride = 2 if stage > 2 and index == 0 else 1
            shortcut = (
                cnn_conv(image, name + ".shortcut", stride)
                if name + ".shortcut.weight" in weights
                else image
            )
            inner = relu(cnn_conv(image, name + ".conv1"))
            inner = relu(cnn_conv(inner, name + ".conv2", stride, 1, 32))
            inner = cnn_conv(inner, name + ".conv3")
            image = relu(add(shortcut, inner))
        stages.append(image)
    image = conv(stages[-1], "visual.backbone.fpn_lateral5")
    for index in [2, 1, 0]:
        resize = net.add_resize(image)
        resize.resize_mode = trt.InterpolationMode.NEAREST
        resize.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        resize.nearest_rounding = trt.ResizeRoundMode.FLOOR
        resize.scales = (1.0, 1.0, 2.0, 2.0)
        image = add(
            resize.get_output(0), conv(stages[index], f"visual.backbone.fpn_lateral{index + 2}")
        )
    image = conv(image, "visual.backbone.fpn_output2", padding=1)
    pool = net.add_pooling_nd(image, trt.PoolingType.AVERAGE, (8, 8))
    pool.stride_nd = (8, 8)
    image = pool.get_output(0)
    image = shuf(shuf(image, (256, 49)), (49, 256), (1, 0))
    image = linear(image, "visual_proj")
    vb = []
    for row in range(7):
        for col in range(7):
            b = [col * 1000 // 7, row * 1000 // 7, (col + 1) * 1000 // 7, (row + 1) * 1000 // 7]
            vb.append(b + [b[3] - b[1], b[2] - b[0]])
    image = add(
        add(image, gather("embeddings.position_embeddings", const(np.arange(49), np.int32))),
        spatial_embeddings(const(vb, np.int32), 49),
    )
    if cfg.get("has_visual_segment_embedding", False):
        image = add(image, const(weights["visual_segment_embedding"].reshape(1, width)))
    hidden = cat([text, norm(image, "visual_LayerNorm")], 0)
    base_bias = weights["encoder.rel_pos_bias.weight"].T[one_d].transpose(2, 0, 1)[None]
    rel = []
    for name, indices in [("x", rx), ("y", ry)]:
        gathered = net.add_gather(
            const(weights["encoder.rel_pos_" + name + "_bias.weight"].T), indices, 0
        ).get_output(0)
        rel.append(shuf(gathered, (1, heads, total, total), (2, 0, 1)))
    full_valid = cat([valid, const(np.ones(visual), np.int32)], 0)
    blocked = op(full_valid, const(np.zeros(1), np.int32), trt.ElementWiseOperation.EQUAL)
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{index}"
        attention = prefix + ".attention.self"
        qkv = linear(hidden, attention + ".qkv_linear")
        pieces = []
        for column in range(3):
            piece = net.add_slice(qkv, (0, column * width), (total, width), (1, 1)).get_output(0)
            if column != 1:
                piece = add(
                    piece,
                    const(
                        weights[attention + (".q_bias" if column == 0 else ".v_bias")].reshape(
                            1, width
                        )
                    ),
                )
            pieces.append(heads_view(piece))
        query, key, value = pieces
        query = mul(query, const(np.full((1, 1, 1, 1), dim**-0.5)))
        scores = net.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = add(add(scores, const(base_bias)), add(*rel))
        scores = net.add_select(
            shuf(blocked, (1, 1, 1, total)),
            const(np.full((1, heads, total, total), np.finfo(work_np).min)),
            scores,
        ).get_output(0)
        softmax = net.add_softmax(scores)
        softmax.axes = 8
        context = net.add_matrix_multiply(
            softmax.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuf(context, (total, width), (0, 2, 1, 3))
        hidden = norm(
            add(hidden, linear(context, prefix + ".attention.output.dense")),
            prefix + ".attention.output.LayerNorm",
        )
        inner = net.add_activation(
            linear(hidden, prefix + ".intermediate.dense"), trt.ActivationType.GELU_ERF
        ).get_output(0)
        hidden = norm(
            add(hidden, linear(inner, prefix + ".output.dense")), prefix + ".output.LayerNorm"
        )
    features = net.add_slice(hidden, (0, 0), (length, width), (1, 1)).get_output(0)
    if features.dtype != trt.float32:
        features = net.add_cast(features, trt.float32).get_output(0)
    features.name = "features"
    net.mark_output(features)
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError("LayoutLMv2 document encoder build failed")
    writer.set_header(family="layoutlmv2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", bytes(plan))
    writer.add_bytes("tokenizer.json", tokenizer._tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        dict(
            sequence_length=length,
            hidden_size=width,
            image_size=224,
            vocab_size=cfg["vocab_size"],
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.cls_token_id,
            eos_token_id=tokenizer.sep_token_id,
            cls_box=tokenizer.cls_token_box,
            sep_box=tokenizer.sep_token_box,
            pad_box=tokenizer.pad_token_box,
            spatial_buckets=spatial_buckets.tolist(),
        ),
    )
