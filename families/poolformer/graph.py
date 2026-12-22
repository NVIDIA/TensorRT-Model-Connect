# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT network for PoolFormerForImageClassification.

The engine computes in fp16 (the default) or FP32. Its input pixels and output logits
are FP32 in both cases. In fp16 the residual stream, the layer scales and the
GroupNorm statistics stay FP32: the last stage carries values up to about 6000, where
fp16 rounds in steps of 4 and drops the block updates; the token mixer, the MLP
convolutions, the patch embeddings and the classifier run in fp16.
"""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .config import Config

_TYPES = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


class _Graph:
    """TensorRT graph helpers keeping constant buffers alive until build.

    Checkpoint weights are validated as float32 and stored in the compute type
    ``precision`` unless a caller asks for another type.
    """

    def __init__(
        self,
        network: trt.INetworkDefinition,
        weights: dict[str, np.ndarray],
        precision: str = "fp32",
        quant_ctx=None,
    ) -> None:
        self.network = network
        self.quant_ctx = quant_ctx
        self.weights = weights
        self.trt_type, self.dtype = _TYPES[precision]
        self._keep_alive: list[np.ndarray] = []

    def weight(self, name: str, shape: tuple[int, ...], dtype: type | None = None) -> np.ndarray:
        value = self.weights.get(name)
        if value is None:
            raise ValueError(f"PoolFormer checkpoint is missing {name}")
        if value.shape != shape or value.dtype != np.float32:
            raise ValueError(
                f"PoolFormer weight {name} must be float32 with shape {shape}, "
                f"got {value.dtype} {value.shape}"
            )
        if not np.isfinite(value).all():
            raise ValueError(f"PoolFormer weight {name} contains non-finite values")
        array = np.ascontiguousarray(value, dtype=self.dtype if dtype is None else dtype)
        self._keep_alive.append(array)
        return array

    def constant(self, shape: tuple[int, ...], value, dtype: type | None = None) -> trt.ITensor:
        array = np.ascontiguousarray(
            np.asarray(value, dtype=self.dtype if dtype is None else dtype).reshape(shape)
        )
        self._keep_alive.append(array)
        return self.network.add_constant(shape, trt.Weights(array)).get_output(0)

    def cast(self, inp: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if inp.dtype == dtype:
            return inp
        return self.network.add_cast(inp, dtype).get_output(0)

    def binary(
        self, left: trt.ITensor, right: trt.ITensor, op: trt.ElementWiseOperation
    ) -> trt.ITensor:
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.SUM)

    def sub(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.SUB)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.PROD)

    def div(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.binary(left, right, trt.ElementWiseOperation.DIV)

    def conv2d(
        self,
        inp: trt.ITensor,
        name: str,
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int,
        padding: int,
    ) -> trt.ITensor:
        kernel_weights = self.weight(f"{name}.weight", (out_channels, in_channels, kernel, kernel))
        bias_weights = self.weight(f"{name}.bias", (out_channels,))
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(name):
            layer = self.network.add_convolution_nd(
                self.quant_ctx.quantize_input(self.network, inp, name),
                out_channels,
                (kernel, kernel),
                trt.Weights(self.trt_type),
                trt.Weights(bias_weights),
            )
            layer.set_input(1, self.quant_ctx.kernel(self.network, name))
        else:
            layer = self.network.add_convolution_nd(
                inp,
                out_channels,
                (kernel, kernel),
                trt.Weights(kernel_weights),
                trt.Weights(bias_weights),
            )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        return layer.get_output(0)

    def group_norm_1(self, inp: trt.ITensor, name: str, channels: int, eps: float) -> trt.ITensor:
        """GroupNorm(num_groups=1, num_channels=C, eps=1e-5) over NCHW axes (1, 2, 3).

        The statistics are computed in FP32 in both precisions (the squared deviations
        of the last stage exceed the fp16 range); the output is in the compute type.
        """
        axes = (1 << 1) | (1 << 2) | (1 << 3)
        value = self.cast(inp, trt.float32)
        mean = self.network.add_reduce(value, trt.ReduceOperation.AVG, axes, True).get_output(0)
        centered = self.sub(value, mean)
        variance = self.network.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, axes, True
        ).get_output(0)
        shifted = self.add(variance, self.constant((1, 1, 1, 1), eps, np.float32))
        std = self.network.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
        normed = self.cast(self.div(centered, std), self.trt_type)
        gamma = self.constant((1, channels, 1, 1), self.weight(f"{name}.weight", (channels,)))
        beta = self.constant((1, channels, 1, 1), self.weight(f"{name}.bias", (channels,)))
        return self.add(self.mul(normed, gamma), beta)

    def pool_token_mixer(self, inp: trt.ITensor, pool_size: int) -> trt.ITensor:
        """PoolFormerPooling: AvgPool2d(k, stride=1, pad=k//2, count_include_pad=False) - x."""
        pool = self.network.add_pooling_nd(inp, trt.PoolingType.AVERAGE, (pool_size, pool_size))
        pool.stride_nd = (1, 1)
        pool.padding_nd = (pool_size // 2, pool_size // 2)
        pool.average_count_excludes_padding = True
        return self.sub(pool.get_output(0), inp)

    def gelu(self, inp: trt.ITensor) -> trt.ITensor:
        """Exact Gaussian Error Linear Unit matching PyTorch nn.GELU(approximate='none')."""
        scaled = self.mul(inp, self.constant((1, 1, 1, 1), math.sqrt(0.5)))
        erf = self.network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        gate = self.add(erf, self.constant((1, 1, 1, 1), 1.0))
        return self.mul(self.mul(inp, self.constant((1, 1, 1, 1), 0.5)), gate)


def _residual_add(
    graph: _Graph, hidden: trt.ITensor, branch: trt.ITensor, scale: str | None, channels: int
) -> trt.ITensor:
    """``hidden + layer_scale * branch`` in FP32 (the residual stream type)."""
    branch = graph.cast(branch, trt.float32)
    if scale is not None:
        gain = graph.constant(
            (1, channels, 1, 1), graph.weight(scale, (channels,), np.float32), np.float32
        )
        branch = graph.mul(gain, branch)
    return graph.add(hidden, branch)


def _block(
    graph: _Graph,
    hidden: trt.ITensor,
    name: str,
    channels: int,
    intermediate: int,
    cfg: Config,
) -> trt.ITensor:
    scales = (
        (f"{name}.layer_scale_1", f"{name}.layer_scale_2") if cfg.use_layer_scale else (None, None)
    )
    normed = graph.group_norm_1(hidden, f"{name}.before_norm", channels, cfg.group_norm_eps)
    mixed = graph.pool_token_mixer(normed, cfg.pool_size)
    hidden = _residual_add(graph, hidden, mixed, scales[0], channels)

    normed = graph.group_norm_1(hidden, f"{name}.after_norm", channels, cfg.group_norm_eps)
    inner = graph.conv2d(normed, f"{name}.output.conv1", channels, intermediate, 1, 1, 0)
    mlp_out = graph.conv2d(
        graph.gelu(inner), f"{name}.output.conv2", intermediate, channels, 1, 1, 0
    )
    return _residual_add(graph, hidden, mlp_out, scales[1], channels)


def serialize(
    weights: dict[str, np.ndarray],
    cfg: Config,
    *,
    verbose: bool,
    precision: str = "fp16",
    quant_ctx=None,
) -> bytes:
    """Build and serialize one strongly typed TensorRT engine for PoolFormer."""
    if precision not in _TYPES:
        raise ValueError(f"PoolFormer builds in fp16 or fp32, not {precision!r}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        from .quantization import configure_fp8_build

        configure_fp8_build(builder_config, quant_ctx)

    graph = _Graph(network, weights, precision, quant_ctx)
    pixels = network.add_input(
        "pixel_values", trt.float32, (1, cfg.num_channels, cfg.image_size, cfg.image_size)
    )
    hidden = pixels
    for stage in range(cfg.num_encoder_blocks):
        in_channels = cfg.num_channels if stage == 0 else cfg.hidden_sizes[stage - 1]
        out_channels = cfg.hidden_sizes[stage]
        hidden = graph.conv2d(
            graph.cast(hidden, graph.trt_type),
            f"poolformer.encoder.patch_embeddings.{stage}.projection",
            in_channels,
            out_channels,
            cfg.patch_sizes[stage],
            cfg.strides[stage],
            cfg.paddings[stage],
        )
        hidden = graph.cast(hidden, trt.float32)
        intermediate = cfg.intermediate_size(stage)
        for layer_idx in range(cfg.depths[stage]):
            hidden = _block(
                graph,
                hidden,
                f"poolformer.encoder.block.{stage}.{layer_idx}",
                out_channels,
                intermediate,
                cfg,
            )

    final_channels = cfg.hidden_sizes[-1]
    hidden = graph.group_norm_1(hidden, "norm", final_channels, cfg.group_norm_eps)
    pooled = network.add_reduce(
        hidden, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), False
    ).get_output(0)

    num_classes = len(cfg.labels)
    head_weight = graph.constant(
        (num_classes, final_channels),
        graph.weight("classifier.weight", (num_classes, final_channels)),
    )
    head_bias = graph.constant((1, num_classes), graph.weight("classifier.bias", (num_classes,)))
    logits = graph.add(
        network.add_matrix_multiply(
            pooled, trt.MatrixOperation.NONE, head_weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0),
        head_bias,
    )
    logits = graph.cast(logits, trt.float32)
    logits.name = "logits"
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("PoolFormer TensorRT engine build failed")
    return bytes(plan)
