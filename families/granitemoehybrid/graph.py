# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Granite 4.0 Hybrid token step network."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16
from .config import HybridConfig


_NONE = trt.MatrixOperation.NONE
_TRANSPOSE = trt.MatrixOperation.TRANSPOSE
_EW = trt.ElementWiseOperation


def layer_tensor_name(stem: str, layer: int) -> str:
    return f"{stem}_{layer}"


class _Graph:
    """Network plus the host arrays its raw-pointer constants reference."""

    def __init__(self, network: trt.INetworkDefinition, work: trt.DataType, quant_ctx=None) -> None:
        self.net = network
        self.work = work
        self.quant_ctx = quant_ctx
        self._keep: list[np.ndarray] = []

    def const(self, array: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.ascontiguousarray(array)
        shape = tuple(array.shape) if shape is None else shape
        # TensorRT keeps only a pointer to the host data; every array must outlive the build.
        self._keep.append(array)
        if array.dtype == BF16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.net.add_constant(shape, weights).get_output(0)

    def scalar(self, value: float, rank: int, dtype: trt.DataType) -> trt.ITensor:
        tensor = self.const(np.full((1,) * rank, value, dtype=np.float32))
        return self.cast(tensor, dtype)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.net.add_cast(tensor, dtype).get_output(0)

    def ew(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.net.add_elementwise(a, b, op).get_output(0)

    def unary(self, a: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.net.add_unary(a, op).get_output(0)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(
        self, x: trt.ITensor, weight: np.ndarray, *, fp32: bool = False, name: str | None = None
    ) -> trt.ITensor:
        """``x @ weight.T`` for a ``[out, in]`` checkpoint weight.

        A projection ``name`` (``layers.N.<stem>``) that the quantization context lists runs as
        an FP8 GEMM whose Dequantize writes FP32 with ``fp32`` and the work type otherwise.
        """
        if name is not None and self.quant_ctx is not None and self.quant_ctx.quantized(name):
            dtype = trt.float32 if fp32 else self.work
            return self.quant_ctx.linear(self.net, x, weight, name, dtype)
        rank = len(x.shape)
        w = self.const(weight, (1,) * (rank - 2) + tuple(weight.shape))
        return self.matmul(x, w, _TRANSPOSE, fp32=fp32)

    def matmul(self, x, weight, operation, *, fp32):
        if fp32:
            x = self.cast(x, trt.float32)
            weight = self.cast(weight, trt.float32)
        return self.net.add_matrix_multiply(x, _NONE, weight, operation).get_output(0)

    def rms_norm(
        self,
        x: trt.ITensor,
        gamma: np.ndarray,
        eps: float,
        axis: int,
        *,
        output_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """``gamma * (x / sqrt(mean(x^2) + eps)).to(dtype)`` with FP32 statistics."""
        rank = len(x.shape)
        xf = self.cast(x, trt.float32)
        magnitude = self.unary(xf, trt.UnaryOperation.ABS)
        peak = self.net.add_reduce(
            magnitude, trt.ReduceOperation.MAX, 1 << axis, keep_dims=True
        ).get_output(0)
        # Scale before squaring, including when finite BF16 inputs exceed sqrt(FLT_MAX).
        scale = self.ew(peak, self.scalar(math.sqrt(eps), rank, trt.float32), _EW.MAX)
        scaled = self.ew(xf, scale, _EW.DIV)
        scaled_eps = self.ew(
            self.ew(self.scalar(eps, rank, trt.float32), scale, _EW.DIV), scale, _EW.DIV
        )
        mean = self.net.add_reduce(
            self.ew(scaled, scaled, _EW.PROD), trt.ReduceOperation.AVG, 1 << axis, keep_dims=True
        ).get_output(0)
        denom = self.unary(self.ew(mean, scaled_eps, _EW.SUM), trt.UnaryOperation.SQRT)
        normalized = self.ew(scaled, denom, _EW.DIV)
        shape = [1] * rank
        shape[axis] = gamma.shape[0]
        dtype = x.dtype if output_dtype is None else output_dtype
        affine = self.cast(self.const(gamma, tuple(shape)), dtype)
        return self.ew(self.cast(normalized, dtype), affine, _EW.PROD)

    def silu(self, x: trt.ITensor) -> trt.ITensor:
        sigmoid = self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.ew(x, sigmoid, _EW.PROD)


def _partition(graph: _Graph, values: trt.ITensor, widths: tuple[int, ...]):
    start = 0
    for width in widths:
        piece = graph.net.add_slice(values, (0, start), (1, width), (1, 1)).get_output(0)
        yield piece
        start += width


def _float_projection(g: _Graph, x: trt.ITensor, weights: np.ndarray, name: str) -> trt.ITensor:
    # Matrix multiplication consumes strongly typed model activations. Its
    # result is widened before any further multiplication or reduction.
    return g.cast(g.linear(x, weights, name=name), trt.float32)


def _output(g: _Graph, tensor: trt.ITensor, name: str) -> None:
    tensor.name = name
    g.net.mark_output(tensor)


def _softplus(g: _Graph, x: trt.ITensor) -> trt.ITensor:
    # exp(-abs(x)) stays in [0, 1] for all finite x. The negative tail
    # uses exp(x) directly to avoid rounding 1 + exp(x) to one.
    neg_abs = g.unary(g.unary(x, trt.UnaryOperation.ABS), trt.UnaryOperation.NEG)
    exp_term = g.unary(neg_abs, trt.UnaryOperation.EXP)
    rank = len(x.shape)
    one = g.scalar(1.0, rank, trt.float32)
    zero = g.scalar(0.0, rank, trt.float32)
    cutoff = g.scalar(-8.0, rank, trt.float32)
    central = g.ew(
        g.ew(x, zero, _EW.MAX),
        g.unary(g.ew(one, exp_term, _EW.SUM), trt.UnaryOperation.LOG),
        _EW.SUM,
    )
    return g.net.add_select(g.ew(x, cutoff, _EW.LESS), exp_term, central).get_output(0)


def _attention(g: _Graph, cfg: HybridConfig, x, layer_weights, mask, capacity, layer):
    prefix = f"layers.{layer}.self_attn."
    q = _float_projection(g, x, layer_weights["q_proj.weight"], prefix + "q_proj")
    k = g.linear(x, layer_weights["k_proj.weight"], name=prefix + "k_proj")
    v = g.linear(x, layer_weights["v_proj.weight"], name=prefix + "v_proj")
    history = []
    for stem, current in (("k", k), ("v", v)):
        cached = g.net.add_input(
            layer_tensor_name(f"cache_{stem}", layer), g.work, (capacity, cfg.kv_width)
        )
        full = g.net.add_concatenation([cached, current])
        full.axis = 0
        split = g.net.add_shuffle(g.cast(full.get_output(0), trt.float32))
        split.reshape_dims = (capacity + 1, cfg.num_key_value_heads, cfg.head_dim)
        split.second_transpose = trt.Permutation([1, 0, 2])
        history.append(split.get_output(0))
        _output(g, current, layer_tensor_name(f"present_{stem}", layer))
    keys, values = history
    q = g.reshape(
        q,
        (
            cfg.num_key_value_heads,
            cfg.num_attention_heads // cfg.num_key_value_heads,
            cfg.head_dim,
        ),
    )
    q = g.ew(q, g.scalar(cfg.attention_multiplier, 3, trt.float32), _EW.PROD)
    scores = g.matmul(q, keys, _TRANSPOSE, fp32=True)
    mask = g.reshape(mask, (1, 1, capacity + 1))
    allowed = g.ew(mask, g.const(np.zeros((1, 1, 1), dtype=np.int32)), _EW.GREATER)
    negative_inf = g.scalar(float("-inf"), 3, trt.float32)
    scores = g.net.add_select(allowed, scores, negative_inf).get_output(0)
    softmax = g.net.add_softmax(scores)
    softmax.axes = 1 << 2
    context = g.matmul(softmax.get_output(0), values, _NONE, fp32=True)
    return g.linear(
        g.cast(g.reshape(context, (1, cfg.hidden_size)), g.work),
        layer_weights["o_proj.weight"],
        name=prefix + "o_proj",
    )


def _state_decay(g: _Graph, step, biased_step, a_log):
    # exp(-step * exp(a_log)) in the log domain. For a very negative raw
    # step, log(softplus(x)) equals x to FP32 accuracy even when softplus
    # itself underflows. A large rate can still make that step significant.
    cutoff = g.scalar(-16.0, len(step.shape), trt.float32)
    log_step = g.unary(step, trt.UnaryOperation.LOG)
    log_step = g.net.add_select(
        g.ew(biased_step, cutoff, _EW.LESS), biased_step, log_step
    ).get_output(0)
    rate_times_step = g.unary(g.ew(log_step, a_log, _EW.SUM), trt.UnaryOperation.EXP)
    return g.unary(g.unary(rate_times_step, trt.UnaryOperation.NEG), trt.UnaryOperation.EXP)


def _mamba(g: _Graph, cfg: HybridConfig, x, weights, layer: int):
    h, p, n = cfg.mamba_n_heads, cfg.mamba_d_head, cfg.mamba_d_state
    inner, conv, taps = cfg.mamba_inner, cfg.conv_width, cfg.mamba_d_conv
    projected = g.linear(x, weights["in_proj.weight"], name=f"layers.{layer}.mamba.in_proj")
    gate, conv_input, dt = _partition(g, projected, (inner, conv, h))
    old_conv = g.net.add_input(layer_tensor_name("conv_in", layer), g.work, (conv, taps))
    tail = g.net.add_slice(old_conv, (0, 1), (conv, taps - 1), (1, 1)).get_output(0)
    history = g.net.add_concatenation([tail, g.reshape(conv_input, (conv, 1))])
    history.axis = 1
    new_conv = history.get_output(0)
    _output(g, new_conv, layer_tensor_name("conv_out", layer))

    kernel = g.cast(g.const(weights["conv1d.weight"].reshape(conv, taps)), trt.float32)
    product = g.ew(g.cast(new_conv, trt.float32), kernel, _EW.PROD)
    summed = g.net.add_reduce(product, trt.ReduceOperation.SUM, 1 << 1, keep_dims=False).get_output(
        0
    )
    bias = g.cast(g.const(weights["conv1d.bias"]), trt.float32)
    conv_hidden = g.silu(g.ew(summed, bias, _EW.SUM))
    value, b, c = _partition(g, g.reshape(conv_hidden, (1, conv)), (inner, n, n))

    dt_bias = g.cast(g.const(weights["dt_bias"], (1, h)), trt.float32)
    biased_step = g.ew(g.cast(dt, trt.float32), dt_bias, _EW.SUM)
    biased_step = g.reshape(biased_step, (h, 1, 1))
    step = _softplus(g, biased_step)
    a_log = g.cast(g.const(weights["A_log"], (h, 1, 1)), trt.float32)
    decay = _state_decay(g, step, biased_step, a_log)
    b = g.reshape(b, (1, 1, n))
    value = g.reshape(value, (h, p, 1))
    update = g.ew(g.ew(step, b, _EW.PROD), value, _EW.PROD)

    old_state = g.net.add_input(layer_tensor_name("ssm_in", layer), trt.float32, (h, p, n))
    state = g.ew(g.ew(decay, old_state, _EW.PROD), update, _EW.SUM)
    _output(g, state, layer_tensor_name("ssm_out", layer))
    c = g.reshape(c, (1, n, 1))
    y = g.matmul(state, c, _NONE, fp32=True)
    skip = g.cast(g.const(weights["D"], (h, 1, 1)), trt.float32)
    y = g.reshape(g.ew(y, g.ew(skip, value, _EW.PROD), _EW.SUM), (1, inner))
    gated = g.ew(y, g.silu(g.cast(gate, trt.float32)), _EW.PROD)
    normalized = g.rms_norm(gated, weights["norm.weight"], cfg.rms_norm_eps, 1, output_dtype=g.work)
    return g.linear(normalized, weights["out_proj.weight"], name=f"layers.{layer}.mamba.out_proj")


def _shared_mlp(g: _Graph, normed, in_weight, out_weight, width: int, layer: int | None = None):
    prefix = None if layer is None else f"layers.{layer}.shared_mlp."
    mlp = g.linear(normed, in_weight, fp32=True, name=prefix and prefix + "input_linear")
    gate, value = _partition(g, mlp, (width, width))
    return g.linear(
        g.ew(g.silu(gate), value, _EW.PROD),
        out_weight,
        fp32=True,
        name=prefix and prefix + "output_linear",
    )


def _residual(g: _Graph, residual, update, scale: float):
    scale = g.scalar(scale, 2, trt.float32)
    scaled = g.ew(g.cast(update, trt.float32), scale, _EW.PROD)
    return g.cast(g.ew(g.cast(residual, trt.float32), scaled, _EW.SUM), g.work)


def define_network(
    network: trt.INetworkDefinition,
    cfg: HybridConfig,
    weights: dict[str, np.ndarray],
    capacity: int,
    precision: str,
    quant_ctx=None,
) -> _Graph:
    """The token step network; with ``quant_ctx`` its listed projections run as FP8 GEMMs."""
    work = trt.bfloat16 if precision == "bf16" else trt.float32
    if work == trt.float32:
        weights = {
            name: np.ascontiguousarray(value, dtype=np.float32) for name, value in weights.items()
        }
    g = _Graph(network, work, quant_ctx)
    token = network.add_input("token_id", trt.int32, (1,))
    mask = network.add_input("attention_mask", trt.int32, (capacity + 1,))
    embedding = g.const(weights["model.embed_tokens.weight"])
    x = network.add_gather(embedding, token, 0).get_output(0)
    x = g.cast(
        g.ew(g.cast(x, trt.float32), g.scalar(cfg.embedding_multiplier, 2, trt.float32), _EW.PROD),
        work,
    )
    for layer, kind in enumerate(cfg.layer_types):
        prefix = f"model.layers.{layer}."
        layer_weights = {
            name[len(prefix) :]: value for name, value in weights.items() if name.startswith(prefix)
        }
        normed = g.rms_norm(x, layer_weights["input_layernorm.weight"], cfg.rms_norm_eps, 1)
        if kind == "mamba":
            mamba = {
                name[6:]: value
                for name, value in layer_weights.items()
                if name.startswith("mamba.")
            }
            update = _mamba(g, cfg, normed, mamba, layer)
        else:
            attn = {
                name[10:]: value
                for name, value in layer_weights.items()
                if name.startswith("self_attn.")
            }
            update = _attention(g, cfg, normed, attn, mask, capacity, layer)
        x = _residual(g, x, update, cfg.residual_multiplier)
        normed = g.rms_norm(
            x, layer_weights["post_attention_layernorm.weight"], cfg.rms_norm_eps, 1
        )
        update = _shared_mlp(
            g,
            normed,
            layer_weights["shared_mlp.input_linear.weight"],
            layer_weights["shared_mlp.output_linear.weight"],
            cfg.shared_intermediate_size,
            layer,
        )
        x = _residual(g, x, update, cfg.residual_multiplier)
    x = g.rms_norm(x, weights["model.norm.weight"], cfg.rms_norm_eps, 1)
    logits = g.matmul(x, embedding, _TRANSPOSE, fp32=True)
    _output(g, g.ew(logits, g.scalar(cfg.logits_scaling, 2, trt.float32), _EW.DIV), "logits")
    return g
