# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT graph for the HGNet-V2 stem and four encoder stages."""

import numpy as np
from safetensors.numpy import load_file

from .model import IMAGE_SIZE, LAYERS_PER_BLOCK, STAGES


def fold_batch_norm(kernel, gamma, beta, mean, variance):
    if np.any(variance < 0):
        raise ValueError("HGNetV2 batch normalization requires nonnegative variance")

    # Compute the affine transform in FP64 before converting each fused constant
    # to FP32. The intermediate scale can exceed FP32 even when the fused values fit.
    scale = gamma.astype(np.float64) / np.sqrt(variance.astype(np.float64) + 1e-5)
    with np.errstate(over="ignore", invalid="ignore"):
        weight = (kernel * scale[:, None, None, None]).astype(np.float32)
        bias = (beta - mean * scale).astype(np.float32)
    if not np.isfinite(weight).all() or not np.isfinite(bias).all():
        raise ValueError("HGNetV2 fused convolution weights must be finite FP32")
    return weight, bias


class _Graph:
    def __init__(self, trt, network, weights, dtype=np.float32):
        self.trt = trt
        self.network = network
        self.weights = weights
        self.dtype = dtype
        self.constants = []

    def _weight(self, name, shape):
        value = self.weights.pop(name, None)
        if (
            value is None
            or value.shape != shape
            or value.dtype != np.float32
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"HGNetV2 tensor {name} must be finite FP32 of shape {shape}")
        return value

    def conv(self, x, name, channels, kernel, *, stride=1, groups=1, activate=True):
        shape = (channels, int(x.shape[1]) // groups, kernel, kernel)
        raw = self._weight(f"{name}.convolution.weight", shape)
        norm = f"{name}.normalization"
        fields = ("weight", "bias", "running_mean", "running_var")
        folded, bias = fold_batch_norm(
            raw, *(self._weight(f"{norm}.{field}", (channels,)) for field in fields)
        )
        if self.dtype != np.float32:
            with np.errstate(over="ignore"):
                folded, bias = folded.astype(self.dtype), bias.astype(self.dtype)
            if not np.isfinite(folded).all() or not np.isfinite(bias).all():
                raise ValueError(f"HGNetV2 fused weights of {name} overflow FP16")
        self.constants.extend((folded, bias))
        counter_name = f"{norm}.num_batches_tracked"
        if counter_name in self.weights:
            counter = self.weights.pop(counter_name)
            if counter.shape != () or counter.dtype != np.int64 or counter.item() < 0:
                raise ValueError(
                    f"HGNetV2 tensor {counter_name} must be a nonnegative int64 scalar"
                )

        layer = self.network.add_convolution_nd(
            x, channels, (kernel, kernel), self.trt.Weights(folded), self.trt.Weights(bias)
        )
        layer.name = name
        layer.stride_nd = (stride, stride)
        layer.padding_nd = ((kernel - 1) // 2,) * 2
        layer.num_groups = groups
        out = layer.get_output(0)
        if activate:
            return self.network.add_activation(out, self.trt.ActivationType.RELU).get_output(0)
        return out

    def concat(self, values):
        layer = self.network.add_concatenation(values)
        layer.axis = 1
        return layer.get_output(0)

    def stem(self, image):
        x = self.conv(image, "embedder.stem1", 32, 3, stride=2)
        x = self.network.add_padding_nd(x, (0, 0), (1, 1)).get_output(0)
        branch = self.conv(x, "embedder.stem2a", 16, 2)
        branch = self.network.add_padding_nd(branch, (0, 0), (1, 1)).get_output(0)
        branch = self.conv(branch, "embedder.stem2b", 32, 2)
        pool = self.network.add_pooling_nd(x, self.trt.PoolingType.MAX, (2, 2))
        pool.stride_nd = (1, 1)
        x = self.concat([pool.get_output(0), branch])
        x = self.conv(x, "embedder.stem3", 32, 3, stride=2)
        return self.conv(x, "embedder.stem4", 64, 1)

    def stage(self, x, index):
        in_channels, mid, out, blocks, kernel, light = STAGES[index]
        prefix = f"encoder.stages.{index}"
        if index != 0:
            x = self.conv(
                x,
                f"{prefix}.downsample",
                in_channels,
                3,
                stride=2,
                groups=in_channels,
                activate=False,
            )
        for block in range(blocks):
            identity = x
            values = [x]
            path = f"{prefix}.blocks.{block}"
            for layer in range(LAYERS_PER_BLOCK):
                name = f"{path}.layers.{layer}"
                if light:
                    x = self.conv(x, f"{name}.conv1", mid, 1, activate=False)
                    x = self.conv(x, f"{name}.conv2", mid, kernel, groups=mid)
                else:
                    x = self.conv(x, name, mid, kernel)
                values.append(x)
            x = self.conv(self.concat(values), f"{path}.aggregation.0", out // 2, 1)
            x = self.conv(x, f"{path}.aggregation.1", out, 1)
            if block != 0:
                x = self.network.add_elementwise(
                    x, identity, self.trt.ElementWiseOperation.SUM
                ).get_output(0)
        return x


def build_plan(weights_path, *, precision="fp16", verbose=False):
    """Serialized plan; ``precision`` is the work precision (fp16 or fp32).

    The input and the three maps stay FP32 at the engine boundary. In fp16 the
    batch norms are folded in FP64, then the folded weights and every activation
    are fp16 (TensorRT strongly typed network).
    """
    if precision not in ("fp16", "fp32"):
        raise ValueError(f"HGNetV2 precision must be fp16 or fp32, got {precision!r}")
    half = precision == "fp16"
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)

    graph = _Graph(trt, network, load_file(weights_path), np.float16 if half else np.float32)
    image = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    x = network.add_cast(image, trt.float16).get_output(0) if half else image
    x = graph.stem(x)
    for index in range(len(STAGES)):
        x = graph.stage(x, index)
        if index > 0:
            output = network.add_cast(x, trt.float32).get_output(0) if half else x
            output.name = f"stage{index + 1}"
            network.mark_output(output)
    if graph.weights:
        raise ValueError(f"Unexpected HGNetV2 checkpoint tensor {min(graph.weights)!r}")
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build HGNetV2")
    return bytes(plan)
