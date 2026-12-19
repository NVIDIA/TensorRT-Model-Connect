# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 TensorRT graph builder for MobileNetV1."""

from __future__ import annotations

import numpy as np

from .checkpoint import MobileNetV1Config, compute_conv_specs

SPATIAL_AXES = (1 << 2) | (1 << 3)


def compute_padding(
    in_height: int,
    in_width: int,
    kernel_size: int,
    stride: int,
    *,
    tf_padding: bool,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return ((pad_top, pad_left), (pad_bottom, pad_right)) matching MobileNetV1ConvLayer.

    Adapted from Transformers v5.2.0 modeling_mobilenet_v1.py (Apache-2.0); see NOTICE.
    """
    if not tf_padding:
        pad = (kernel_size - 1) // 2
        return (pad, pad), (pad, pad)

    if in_height % stride == 0:
        pad_along_h = max(kernel_size - stride, 0)
    else:
        pad_along_h = max(kernel_size - (in_height % stride), 0)

    if in_width % stride == 0:
        pad_along_w = max(kernel_size - stride, 0)
    else:
        pad_along_w = max(kernel_size - (in_width % stride), 0)

    pad_top = pad_along_h // 2
    pad_bottom = pad_along_h - pad_top
    pad_left = pad_along_w // 2
    pad_right = pad_along_w - pad_left
    return (pad_top, pad_left), (pad_bottom, pad_right)


def build_engine(
    cfg: MobileNetV1Config,
    weights: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    verbose: bool = False,
) -> bytes:
    """Build a strongly typed FP32 TensorRT plan for MobileNetV1ForImageClassification."""
    import tensorrt as trt

    def _require_fp32_output(layer, name: str):
        if layer is None:
            raise RuntimeError(f"TensorRT rejected MobileNetV1 layer: {name}")
        tensor = layer.get_output(0)
        if tensor.dtype != trt.float32:
            raise RuntimeError(f"MobileNetV1 tensor {name} must be float32, got {tensor.dtype}")
        return tensor

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)

    pixels = network.add_input(
        "pixel_values", trt.float32, (1, cfg.num_channels, cfg.input_image_h, cfg.input_image_w)
    )
    if pixels is None:
        raise RuntimeError("TensorRT rejected the MobileNetV1 input tensor")

    hidden = pixels
    cur_h = cfg.input_image_h
    cur_w = cfg.input_image_w

    for spec in compute_conv_specs(cfg):
        kernel, bias = weights[spec.prefix]
        pre_pad, post_pad = compute_padding(
            cur_h, cur_w, spec.kernel_size, spec.stride, tf_padding=cfg.tf_padding
        )
        conv = network.add_convolution_nd(
            hidden,
            spec.out_channels,
            (spec.kernel_size, spec.kernel_size),
            np.ascontiguousarray(kernel, dtype=np.float32),
            np.ascontiguousarray(bias, dtype=np.float32),
        )
        if conv is None:
            raise RuntimeError(f"TensorRT rejected convolution {spec.prefix}")
        conv.stride_nd = (spec.stride, spec.stride)
        conv.pre_padding = pre_pad
        conv.post_padding = post_pad
        conv.num_groups = spec.groups
        hidden = _require_fp32_output(conv, f"{spec.prefix}.convolution")

        cur_h = (cur_h + pre_pad[0] + post_pad[0] - spec.kernel_size) // spec.stride + 1
        cur_w = (cur_w + pre_pad[1] + post_pad[1] - spec.kernel_size) // spec.stride + 1
        if tuple(hidden.shape) != (1, spec.out_channels, cur_h, cur_w):
            raise RuntimeError(
                f"Unexpected shape after {spec.prefix}: {tuple(hidden.shape)} "
                f"!= {(1, spec.out_channels, cur_h, cur_w)}"
            )

        if cfg.hidden_act == "relu6":
            act = network.add_activation(hidden, trt.ActivationType.CLIP)
            if act is None:
                raise RuntimeError(f"TensorRT rejected ReLU6 activation {spec.prefix}")
            act.alpha = 0.0
            act.beta = 6.0
        elif cfg.hidden_act == "relu":
            act = network.add_activation(hidden, trt.ActivationType.RELU)
        else:
            raise ValueError(f"Unsupported MobileNetV1 hidden_act: {cfg.hidden_act!r}")
        hidden = _require_fp32_output(act, f"{spec.prefix}.activation")

    pooled = _require_fp32_output(
        network.add_reduce(hidden, trt.ReduceOperation.AVG, SPATIAL_AXES, True),
        "mobilenet_v1.pooler",
    )

    cls_weight, cls_bias = weights["classifier"]
    cls_kernel = np.ascontiguousarray(cls_weight[:, :, None, None], dtype=np.float32)
    cls_layer = network.add_convolution_nd(
        pooled,
        cfg.num_classes,
        (1, 1),
        cls_kernel,
        np.ascontiguousarray(cls_bias, dtype=np.float32),
    )
    cls_out = _require_fp32_output(cls_layer, "classifier")

    reshape = network.add_shuffle(cls_out)
    if reshape is None:
        raise RuntimeError("TensorRT rejected the MobileNetV1 output reshape")
    reshape.reshape_dims = (1, cfg.num_classes)
    logits = _require_fp32_output(reshape, "logits")
    if tuple(logits.shape) != (1, cfg.num_classes):
        raise RuntimeError(f"Unexpected MobileNetV1 output shape: {tuple(logits.shape)}")
    logits.name = "logits"
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the MobileNetV1 classifier")
    return bytes(plan)
