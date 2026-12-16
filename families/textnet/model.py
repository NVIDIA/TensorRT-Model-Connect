# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TextNet backbone with independent main, asymmetric, and identity branches."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def resolve(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "textnet" or cfg.get("architectures") != ["TextNetBackbone"]:
        raise ValueError("textnet requires TextNetBackbone metadata")
    if cfg.get("stem_act_func") != "relu" or cfg.get("stem_num_channels") != 3:
        raise NotImplementedError("textnet requires an RGB ReLU stem")
    if cfg.get("stem_kernel_size") != 3 or cfg.get("stem_stride") != 2:
        raise NotImplementedError("textnet requires a stride-two 3x3 stem")
    depths, widths = cfg["depths"], cfg["hidden_sizes"]
    if len(depths) != 4 or len(widths) != 5 or widths[0] != cfg["stem_out_channels"]:
        raise ValueError("textnet requires four stages following the stem")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in [*depths, *widths]):
        raise ValueError("textnet depths and widths must be positive integers")
    if len(cfg["conv_layer_kernel_sizes"]) != 4 or len(cfg["conv_layer_strides"]) != 4:
        raise ValueError("textnet requires kernels and strides for all four stages")
    stage_strides = [2]
    stride = 2
    for depth, kernels, strides in zip(
        depths, cfg["conv_layer_kernel_sizes"], cfg["conv_layer_strides"]
    ):
        if len(kernels) != depth or len(strides) != depth:
            raise ValueError("textnet stage depth disagrees with its convolutions")
        if any(kernel not in ([3, 3], [3, 1], [1, 3]) for kernel in kernels):
            raise NotImplementedError("textnet supports odd asymmetric 3x3 RepConv kernels")
        if any(value not in (1, 2) for value in strides):
            raise NotImplementedError("textnet supports convolution strides one and two")
        stride *= math.prod(strides)
        stage_strides.append(stride)
    if stride != 32:
        raise NotImplementedError("textnet supports the stride-32 backbone")
    stages = ["stem", "stage1", "stage2", "stage3", "stage4"]
    indices = cfg["out_indices"]
    if (
        not indices
        or any(type(v) is not int or v < 0 or v > 4 for v in indices)
        or indices != sorted(set(indices))
        or cfg["out_features"] != [stages[v] for v in indices]
    ):
        raise ValueError("textnet output names and indices must select ordered backbone stages")
    if not math.isfinite(cfg["batch_norm_eps"]) or cfg["batch_norm_eps"] <= 0:
        raise ValueError("textnet batch norm epsilon must be positive and finite")
    edge = processor.get("size", {}).get("shortest_edge", 0)
    if type(edge) is not int or edge < 32 or edge % 32 or processor.get("size_divisor") != 32:
        raise ValueError("textnet shortest edge must be a positive multiple of 32")
    if (
        processor.get("resample", 2) != 2
        or processor.get("do_center_crop", False)
        or not all(
            processor.get(key, True)
            for key in ("do_resize", "do_rescale", "do_normalize", "do_convert_rgb")
        )
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError(
            "textnet requires bilinear RGB resize without cropping and normalized 1/255 pixels"
        )
    mean, std = processor["image_mean"], processor["image_std"]
    if (
        len(mean) != 3
        or len(std) != 3
        or not all(math.isfinite(v) for v in [*mean, *std])
        or min(std) <= 0
    ):
        raise ValueError("textnet requires finite RGB means and positive deviations")
    return cfg, {
        "shortest_edge": edge,
        "max_image_side": 2 * edge,
        "size_divisor": 32,
        "resample": 2,
        "image_mean": mean,
        "image_std": std,
        "outputs": [
            {"name": stages[v], "channels": widths[v], "stride": stage_strides[v]} for v in indices
        ],
    }


def folded_batch_norm(weights, prefix, epsilon):
    scale = weights[prefix + ".weight"] / np.sqrt(weights[prefix + ".running_var"] + epsilon)
    bias = weights[prefix + ".bias"] - weights[prefix + ".running_mean"] * scale
    return np.ascontiguousarray(scale), np.ascontiguousarray(bias)


def build_engine(weights, cfg, runtime, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)

    def conv(source, convolution, normalization, stride):
        scale, bias = folded_batch_norm(weights, normalization, cfg["batch_norm_eps"])
        weight = np.ascontiguousarray(weights[convolution + ".weight"] * scale[:, None, None, None])
        layer = network.add_convolution_nd(
            source, weight.shape[0], weight.shape[2:], trt.Weights(weight), trt.Weights(bias)
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = tuple((v - 1) // 2 for v in weight.shape[2:])
        return layer.get_output(0)

    def add(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, -1, -1))
    edge, maximum = runtime["shortest_edge"], runtime["max_image_side"]
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "pixel_values", (1, 3, edge, edge), (1, 3, edge, edge), (1, 3, maximum, maximum)
    )
    settings.add_optimization_profile(profile)
    hidden = conv(pixels, "textnet.stem.conv", "textnet.stem.batch_norm", 2)
    hidden = network.add_activation(hidden, trt.ActivationType.RELU).get_output(0)
    outputs = [hidden]
    for stage, (depth, kernels, strides) in enumerate(
        zip(cfg["depths"], cfg["conv_layer_kernel_sizes"], cfg["conv_layer_strides"])
    ):
        for index, (kernel, stride) in enumerate(zip(kernels, strides)):
            prefix = f"textnet.encoder.stages.{stage}.stage.{index}"
            result = conv(hidden, prefix + ".main_conv", prefix + ".main_batch_norm", stride)
            if kernel[1] != 1:
                result = add(
                    result,
                    conv(
                        hidden, prefix + ".vertical_conv", prefix + ".vertical_batch_norm", stride
                    ),
                )
            if kernel[0] != 1:
                result = add(
                    result,
                    conv(
                        hidden,
                        prefix + ".horizontal_conv",
                        prefix + ".horizontal_batch_norm",
                        stride,
                    ),
                )
            if stride == 1 and int(hidden.shape[1]) == cfg["hidden_sizes"][stage + 1]:
                scale, bias = folded_batch_norm(
                    weights, prefix + ".rbr_identity", cfg["batch_norm_eps"]
                )
                identity = network.add_scale(
                    hidden,
                    trt.ScaleMode.CHANNEL,
                    trt.Weights(bias),
                    trt.Weights(scale),
                    trt.Weights(np.ones_like(scale)),
                ).get_output(0)
                result = add(result, identity)
            hidden = network.add_activation(result, trt.ActivationType.RELU).get_output(0)
        outputs.append(hidden)
    for index, output in zip(cfg["out_indices"], runtime["outputs"]):
        tensor = outputs[index]
        tensor.name = output["name"]
        network.mark_output(tensor)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("textnet engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("textnet supports image_to_spatial_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("textnet supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("textnet supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("textnet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("textnet does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.mtp_seq_len,
            request.video_num_frames,
            request.max_sequence_length,
            request.image_height,
            request.image_width,
        )
    ):
        raise NotImplementedError(
            "textnet uses the checkpoint processor and has no language or video build options"
        )
    cfg, runtime = resolve(request.model_dir)
    from safetensors.numpy import load_file

    weights = load_file(str(Path(request.model_dir) / "model.safetensors"))
    writer.set_header(family="textnet", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, runtime, verbose=request.verbose))
    writer.add_json("runtime.json", runtime)
