# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SLANet PP-LCNet image encoder and complete CSP-PAN spatial feature backbone."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def resolve(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if cfg.get("model_type") != "slanet" or cfg.get(
        "architectures", ["SLANetForTableRecognition"]
    ) != ["SLANetForTableRecognition"]:
        raise ValueError("slanet requires its table-recognition checkpoint metadata")
    backbone = cfg.get("backbone_config", {})
    if (
        backbone.get("model_type") != "pp_lcnet"
        or backbone.get("scale") != 1
        or backbone.get("out_indices") != [2, 3, 4, 5]
        or backbone.get("out_features") != ["stage2", "stage3", "stage4", "stage5"]
        or backbone.get("hidden_act", "hardswish") != "hardswish"
        or backbone.get("block_configs") is not None
        or backbone.get("stem_stride", 2) != 2
        or backbone.get("stem_channels", 16) != 16
        or cfg.get("hidden_act", "hardswish") != "hardswish"
        or cfg.get("csp_kernel_size", 5) != 5
        or cfg.get("csp_num_blocks", 1) != 1
        or cfg.get("post_conv_out_channels") != 96
    ):
        raise NotImplementedError(
            "slanet supports the checkpoint PP-LCNet-1x and one-block CSP-PAN backbone"
        )
    if (
        processor.get("size") != dict(height=488, width=488)
        or processor.get("pad_size") != dict(height=488, width=488)
        or processor.get("image_mean") != [0.485, 0.456, 0.406]
        or processor.get("image_std") != [0.229, 0.224, 0.225]
        or not all(
            processor.get(k, True) for k in ("do_resize", "do_pad", "do_normalize", "do_rescale")
        )
        or processor.get("resample", 2) != 2
        or not math.isclose(processor.get("rescale_factor", 1 / 255), 1 / 255)
    ):
        raise NotImplementedError("slanet requires its published 488-pixel ImageNet processor")
    return cfg, dict(
        input_image_h=488,
        input_image_w=488,
        image_mean=processor["image_mean"],
        image_std=processor["image_std"],
        outputs=[dict(name="table_features", channels=96, stride=32)],
    )


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)

    def constant(value):
        array = np.ascontiguousarray(value, dtype=np.float32)
        return network.add_constant(array.shape, array).get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def hard_sigmoid(value):
        offset = network.add_elementwise(
            value, constant(np.full((1, 1, 1, 1), 3.0)), trt.ElementWiseOperation.SUM
        ).get_output(0)
        clipped = network.add_activation(offset, trt.ActivationType.CLIP)
        clipped.alpha = 0.0
        clipped.beta = 6.0
        return network.add_elementwise(
            clipped.get_output(0),
            constant(np.full((1, 1, 1, 1), 6.0)),
            trt.ElementWiseOperation.DIV,
        ).get_output(0)

    def convolution(source, weight, bias, *, stride=1, groups=1, padding=0):
        weight = np.ascontiguousarray(weight, dtype=np.float32)
        layer = network.add_convolution_nd(
            source,
            weight.shape[0],
            tuple(weight.shape[-2:]),
            trt.Weights(weight),
            trt.Weights(np.ascontiguousarray(bias, dtype=np.float32)),
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return layer.get_output(0)

    def conv_bn(source, prefix, *, stride=1, depthwise=False):
        weight = weights[prefix + ".convolution.weight"]
        gamma, beta, mean, variance = [
            weights[prefix + ".normalization." + name]
            for name in ("weight", "bias", "running_mean", "running_var")
        ]
        if not np.isfinite(variance).all() or np.any(variance < 0):
            raise ValueError("slanet checkpoint has invalid BatchNorm running variance")
        scale = gamma / np.sqrt(variance + np.float32(1e-5))
        bias = weights.get(prefix + ".convolution.bias", np.zeros_like(mean))
        bias = (bias - mean) * scale + beta
        weight = weight * scale[:, None, None, None]
        groups = int(source.shape[1]) if depthwise else 1
        hidden = convolution(
            source, weight, bias, stride=stride, groups=groups, padding=weight.shape[-1] // 2
        )
        return multiply(hidden, hard_sigmoid(hidden))

    def separable(source, prefix, *, stride=1):
        source = conv_bn(source, prefix + ".depthwise_convolution", stride=stride, depthwise=True)
        se = prefix + ".squeeze_excitation_module.convolutions."
        if se + "0.weight" in weights:
            pooled = network.add_reduce(
                source, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), True
            ).get_output(0)
            hidden = convolution(pooled, weights[se + "0.weight"], weights[se + "0.bias"])
            hidden = network.add_activation(hidden, trt.ActivationType.RELU).get_output(0)
            hidden = convolution(hidden, weights[se + "2.weight"], weights[se + "2.bias"])
            source = multiply(source, hard_sigmoid(hidden))
        return conv_bn(source, prefix + ".pointwise_convolution")

    def concatenate(a, b):
        joined = network.add_concatenation([a, b])
        joined.axis = 1
        return joined.get_output(0)

    def csp(source, prefix):
        residual = conv_bn(source, prefix + ".conv1")
        source = conv_bn(source, prefix + ".conv2")
        source = conv_bn(source, prefix + ".bottlenecks.0.conv1")
        source = separable(source, prefix + ".bottlenecks.0.conv2")
        return conv_bn(concatenate(source, residual), prefix + ".conv3")

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, 488, 488))
    hidden = conv_bn(pixels, "vision_backbone.encoder.convolution", stride=2)
    # The checkpoint uses the published PP-LCNet-1x stage layout.
    strides = [[1], [2, 1], [2, 1], [2, 1, 1, 1, 1, 1], [2, 1]]
    features = []
    for stage, blocks in enumerate(strides):
        for index, stride in enumerate(blocks):
            hidden = separable(
                hidden, f"vision_backbone.encoder.blocks.{stage}.layers.{index}", stride=stride
            )
        if stage >= 1:
            features.append(hidden)
    prefix = "post_csp_pan"
    projected = [
        conv_bn(feature, f"{prefix}.channel_projector.{i}") for i, feature in enumerate(features)
    ]
    top_down = [projected[-1]]
    for index, lower in enumerate(reversed(projected[:-1])):
        resize = network.add_resize(top_down[-1])
        resize.resize_mode = trt.InterpolationMode.NEAREST
        resize.coordinate_transformation = trt.ResizeCoordinateTransformation.ASYMMETRIC
        resize.nearest_rounding = trt.ResizeRoundMode.FLOOR
        resize.shape = tuple(lower.shape)
        top_down.append(
            csp(concatenate(resize.get_output(0), lower), f"{prefix}.top_down_blocks.{index}")
        )
    pyramid = list(reversed(top_down))
    hidden = pyramid[0]
    for index, higher in enumerate(pyramid[1:]):
        hidden = separable(hidden, f"{prefix}.downsamples.{index}", stride=2)
        hidden = csp(concatenate(hidden, higher), f"{prefix}.bottom_up_blocks.{index}")
    if tuple(hidden.shape) != (1, 96, 16, 16):
        raise ValueError("slanet CSP-PAN output disagrees with its checkpoint grid")
    hidden.name = "table_features"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("slanet engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_spatial_features" or request.backend != "trt":
        raise ValueError("slanet supports image_to_spatial_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("slanet supports unquantized fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("slanet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("slanet does not support max_prefill_tokens")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("slanet supports one image on one GPU")
    if request.fp32_layers or any(
        v is not None
        for v in (request.max_sequence_length, request.mtp_seq_len, request.video_num_frames)
    ):
        raise NotImplementedError("slanet features have no language or video build options")
    if any(v is not None and v != 488 for v in (request.image_height, request.image_width)):
        raise NotImplementedError("slanet uses the checkpoint 488-pixel processor grid")
    cfg, runtime = resolve(request.model_dir)
    from safetensors.torch import load_file

    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    weights = {
        name.removeprefix("backbone."): tensor.float().numpy()
        for name, tensor in tensors.items()
        if name.startswith("backbone.")
    }
    if not weights:
        raise ValueError("slanet checkpoint has no image backbone weights")
    writer.set_header(family="slanet", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json("runtime.json", runtime)
