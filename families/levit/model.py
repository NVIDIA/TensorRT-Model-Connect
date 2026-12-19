# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LeViT convolutional stem, relative-bias attention, and dual teacher heads."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def attention_indices(resolution, stride=1):
    key = np.indices((resolution, resolution)).reshape(2, -1).T
    query = np.asarray(
        [
            (row, column)
            for row in range(0, resolution, stride)
            for column in range(0, resolution, stride)
        ]
    )
    offset = np.abs(query[:, None, :] - key[None, :, :])
    return offset[:, :, 0] * resolution + offset[:, :, 1]


def resolve(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "levit" or cfg.get("architectures") != [
        "LevitForImageClassificationWithTeacher"
    ]:
        raise ValueError("levit requires a LevitForImageClassificationWithTeacher checkpoint")
    if (
        cfg.get("kernel_size", 3),
        cfg.get("stride", 2),
        cfg.get("padding", 1),
        cfg.get("patch_size", 16),
    ) != (3, 2, 1, 16):
        raise NotImplementedError("levit supports four stride-two 3x3 stem convolutions")
    if cfg.get("num_channels", 3) != 3:
        raise ValueError("levit requires RGB images")
    for field in (
        "hidden_sizes",
        "depths",
        "key_dim",
        "num_attention_heads",
        "attention_ratio",
        "mlp_ratio",
    ):
        if len(cfg[field]) != 3 or any(
            not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in cfg[field]
        ):
            raise ValueError(f"levit requires three positive integer entries for {field}")
    size = int(cfg["image_size"])
    if size < 16 or size % 16:
        raise ValueError("levit image size must cover a complete stride-16 patch grid")
    down = cfg["down_ops"]
    if len(down) < 2 or any(
        len(op) != 6 or op[0] != "Subsample" or any(not isinstance(v, int) or v < 1 for v in op[1:])
        for op in down[:2]
    ):
        raise NotImplementedError("levit requires two attention subsampling transitions")
    processed = processor["size"]
    if isinstance(processed, dict):
        processed = processed.get("shortest_edge")
    crop = processor.get("crop_size", {"height": 224, "width": 224})
    if processed != size or crop != {"height": size, "width": size}:
        raise NotImplementedError("levit processor and model must use the same native crop")
    if (
        processor.get("resample", 3) != 3
        or not all(
            processor.get(key, True)
            for key in ("do_resize", "do_center_crop", "do_rescale", "do_normalize")
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "levit requires bicubic resize, center crop, and normalized 1/255 pixels"
        )
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("levit requires finite RGB means and positive deviations")
    return cfg, {
        "input_image_h": size,
        "input_image_w": size,
        "shortest_edge": int(size * (256 / 224)),
        "image_mean": mean,
        "image_std": std,
        "resample": 3,
    }


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)

    def constant(value, shape=None):
        array = np.asarray(value, dtype=np.float32)
        if shape is not None:
            array = array.reshape(shape)
        return network.add_constant(array.shape, np.ascontiguousarray(array)).get_output(0)

    def element(left, right, operation):
        return network.add_elementwise(left, right, operation).get_output(0)

    def add(left, right):
        return element(left, right, trt.ElementWiseOperation.SUM)

    def hardswish(source):
        broadcast = (1,) * len(source.shape)
        shifted = add(source, constant(3, broadcast))
        clipped = network.add_activation(shifted, trt.ActivationType.CLIP)
        clipped.alpha, clipped.beta = 0.0, 6.0
        result = element(source, clipped.get_output(0), trt.ElementWiseOperation.PROD)
        return element(result, constant(1 / 6, broadcast), trt.ElementWiseOperation.PROD)

    def norm_parameters(prefix):
        scale = weights[prefix + ".weight"] / np.sqrt(weights[prefix + ".running_var"] + 1e-5)
        shift = weights[prefix + ".bias"] - scale * weights[prefix + ".running_mean"]
        return scale, shift

    def linear(source, weight, bias):
        result = network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, constant(weight), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        return add(result, constant(bias, (1, -1)))

    def linear_bn(source, prefix):
        scale, bias = norm_parameters(prefix + ".batch_norm")
        weight = weights[prefix + ".linear.weight"] * scale[:, None]
        return linear(source, weight, bias)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def mlp(source, prefix):
        return linear_bn(
            hardswish(linear_bn(source, prefix + ".linear_up")), prefix + ".linear_down"
        )

    def attend(source, prefix, resolution, heads, key_dim, ratio, stride=1):
        count, channels = map(int, source.shape)
        next_resolution = (resolution - 1) // stride + 1
        query_count = next_resolution**2
        value_dim = ratio * key_dim

        def split_projection(projected, dimensions, rows):
            full_width = sum(dimensions)
            if projected.shape != (rows, heads * full_width):
                raise ValueError(f"levit invalid attention projection shape: {prefix}")
            blocked = shuffle(projected, (1, rows, heads, full_width))
            offset = 0
            outputs = []
            for width in dimensions:
                part = network.add_slice(
                    blocked, (0, 0, 0, offset), (1, rows, heads, width), (1, 1, 1, 1)
                ).get_output(0)
                outputs.append(shuffle(part, (1, rows, heads, width), (0, 2, 1, 3)))
                offset += width
            return outputs

        if stride == 1:
            q, k, v = split_projection(
                linear_bn(source, prefix + ".queries_keys_values"),
                (key_dim, key_dim, value_dim),
                count,
            )
        else:
            k, v = split_projection(
                linear_bn(source, prefix + ".keys_values"), (key_dim, value_dim), count
            )
            grid = shuffle(source, (resolution, resolution, channels))
            sampled = network.add_slice(
                grid, (0, 0, 0), (next_resolution, next_resolution, channels), (stride, stride, 1)
            ).get_output(0)
            query = linear_bn(shuffle(sampled, (query_count, channels)), prefix + ".queries")
            q = split_projection(query, (key_dim,), query_count)[0]
        indices = attention_indices(resolution, stride)
        index_key = prefix + ".attention_bias_idxs"
        if index_key in weights and not np.array_equal(weights[index_key], indices):
            raise ValueError("levit checkpoint relative-position ordering is incompatible")
        table = weights[prefix + ".attention_biases"]
        if table.shape != (heads, resolution * resolution):
            raise ValueError("levit relative attention bias does not cover the spatial grid")
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = element(
            scores, constant(key_dim**-0.5, (1, 1, 1, 1)), trt.ElementWiseOperation.PROD
        )
        scores = add(scores, constant(table[:, indices][None]))
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (1, heads, query_count, value_dim), (0, 2, 1, 3))
        context = shuffle(context, (query_count, heads * value_dim))
        return linear_bn(hardswish(context), prefix + ".projection")

    size = cfg["image_size"]
    hidden = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    for index in range(1, 5):
        prefix = f"levit.patch_embeddings.embedding_layer_{index}"
        scale, bias = norm_parameters(prefix + ".batch_norm")
        weight = weights[prefix + ".convolution.weight"] * scale[:, None, None, None]
        layer = network.add_convolution_nd(
            hidden,
            int(weight.shape[0]),
            tuple(weight.shape[-2:]),
            trt.Weights(np.ascontiguousarray(weight)),
            trt.Weights(np.ascontiguousarray(bias)),
        )
        layer.stride_nd, layer.padding_nd = (2, 2), (1, 1)
        hidden = layer.get_output(0)
        if index != 4:
            hidden = hardswish(hidden)
    _, channels, height, width = map(int, hidden.shape)
    hidden = shuffle(hidden, (channels, height * width), (1, 0))
    resolution = size // 16
    for stage, depth in enumerate(cfg["depths"]):
        prefix = f"levit.encoder.stages.{stage}.layers"
        observed = {int(name.split(".")[5]) for name in weights if name.startswith(prefix + ".")}
        count = 2 * depth + (2 if stage != 2 else 0)
        if observed != set(range(count)):
            raise ValueError("levit stage depth disagrees with checkpoint")
        for index in range(depth):
            attention = f"{prefix}.{2 * index}.module"
            hidden = add(
                hidden,
                attend(
                    hidden,
                    attention,
                    resolution,
                    cfg["num_attention_heads"][stage],
                    cfg["key_dim"][stage],
                    cfg["attention_ratio"][stage],
                ),
            )
            hidden = add(hidden, mlp(hidden, f"{prefix}.{2 * index + 1}.module"))
        if stage != 2:
            _, key_dim, heads, ratio, _, stride = cfg["down_ops"][stage]
            hidden = attend(
                hidden, f"{prefix}.{2 * depth}", resolution, heads, key_dim, ratio, stride
            )
            resolution = (resolution - 1) // stride + 1
            hidden = add(hidden, mlp(hidden, f"{prefix}.{2 * depth + 1}.module"))
    pooled = network.add_reduce(hidden, trt.ReduceOperation.AVG, 1 << 0, True).get_output(0)
    logits = []
    for prefix in ("classifier", "classifier_distill"):
        scale, shift = norm_parameters(prefix + ".batch_norm")
        normalized = add(
            element(pooled, constant(scale, (1, -1)), trt.ElementWiseOperation.PROD),
            constant(shift, (1, -1)),
        )
        logits.append(
            linear(normalized, weights[prefix + ".linear.weight"], weights[prefix + ".linear.bias"])
        )
    averaged = element(add(*logits), constant(0.5, (1, 1)), trt.ElementWiseOperation.PROD)
    averaged.name = "logits"
    network.mark_output(averaged)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("levit engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_class_scores" or request.backend != "trt":
        raise ValueError("levit supports image_to_class_scores on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("levit supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("levit supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("levit does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("levit does not support max_prefill_tokens")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.max_sequence_length is not None
    ):
        raise NotImplementedError("levit does not support language or video build options")
    cfg, runtime = resolve(request.model_dir)
    if any(
        value is not None and value != cfg["image_size"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("levit uses the checkpoint processor resolution")
    from safetensors.numpy import load_file

    weights = load_file(str(Path(request.model_dir) / "model.safetensors"))
    classes = weights["classifier.linear.weight"].shape[0]
    labels = cfg.get("id2label", {})
    if weights["classifier_distill.linear.weight"].shape[0] != classes or set(labels) != {
        str(i) for i in range(classes)
    }:
        raise ValueError("levit classifier heads and label vocabulary must agree")
    runtime.update(
        num_classes=classes, labels=[labels[str(i)] for i in range(classes)], vocabulary_id=""
    )
    writer.set_header(family="levit", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json("runtime.json", runtime)
    writer.add_json(
        "image_input_limits.json", {"max_decoded_pixels": 16_000_000, "max_decode_bytes": 512 << 20}
    )
