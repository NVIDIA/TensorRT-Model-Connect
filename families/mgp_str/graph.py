# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for MGP-STR with explicit precision boundaries.

fp32 and bf16 builds run every projection and the attention in FP32 (bf16 only stores the
projection weights in bf16). The fp16 build runs the encoder projections, the attention
and the three classification heads in fp16; the residual stream, every layer norm, the
$A^3$ token selection and the output logits stay in FP32.
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import A3_GROUPS, MgpstrBundleConfig

SUPPORTED_PRECISIONS = frozenset({"fp32", "fp16", "bf16"})


class _Graph:
    """Strongly typed network wrapper keeping BF16 host buffers alive through build."""

    def __init__(self, network: trt.INetworkDefinition, precision: str) -> None:
        self.network = network
        self.precision = precision
        self.work_trt = (
            trt.float16
            if precision == "fp16"
            else trt.bfloat16
            if precision == "bf16"
            else trt.float32
        )
        # fp16 runs projections and attention in fp16; fp32 and bf16 compute them in FP32.
        self.compute_trt = trt.float16 if precision == "fp16" else trt.float32
        self._keepalive: list[np.ndarray] = []

    @staticmethod
    def _contiguous(values: np.ndarray) -> np.ndarray:
        array = np.asarray(values)
        return array if array.flags.c_contiguous else array.copy(order="C")

    def _to_work_array(self, values: np.ndarray, name: str) -> np.ndarray:
        f32 = self._contiguous(np.asarray(values, dtype=np.float32))
        if not np.isfinite(f32).all():
            raise ValueError(f"mgp_str weight {name} contains non-finite values")
        if self.precision == "fp16":
            casted = f32.astype(np.float16)
            if not np.isfinite(casted).all():
                raise ValueError(f"mgp_str weight {name} overflows float16")
            return self._contiguous(casted)
        if self.precision == "bf16":
            casted = f32.astype(ml_dtypes.bfloat16)
            if not np.isfinite(casted.astype(np.float32)).all():
                raise ValueError(f"mgp_str weight {name} overflows bfloat16")
            return self._contiguous(casted)
        return f32

    def trt_weights(self, values: np.ndarray) -> trt.Weights:
        array = self._contiguous(values)
        self._keepalive.append(array)
        if array.dtype == ml_dtypes.bfloat16:
            return trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        if array.dtype not in (np.float16, np.float32, np.int32, np.int64):
            raise TypeError(f"mgp_str unsupported constant dtype {array.dtype}")
        return trt.Weights(array)

    def const_fp32(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = self._contiguous(np.asarray(values, dtype=np.float32))
        if not np.isfinite(array).all():
            raise ValueError("mgp_str FP32 constant contains non-finite values")
        dims = tuple(array.shape if shape is None else shape)
        return self.network.add_constant(dims, self.trt_weights(array)).get_output(0)

    def const_work(
        self, values: np.ndarray, name: str, shape: tuple[int, ...] | None = None
    ) -> trt.ITensor:
        array = self._to_work_array(values, name)
        dims = tuple(array.shape if shape is None else shape)
        layer = self.network.add_constant(dims, self.trt_weights(array))
        layer.name = name
        return layer.get_output(0)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def add_fp32(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.network.add_elementwise(
            self.cast(a, trt.float32), self.cast(b, trt.float32), trt.ElementWiseOperation.SUM
        ).get_output(0)

    def mul_fp32(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.network.add_elementwise(
            self.cast(a, trt.float32), self.cast(b, trt.float32), trt.ElementWiseOperation.PROD
        ).get_output(0)

    def layer_norm_fp32(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
    ) -> trt.ITensor:
        """LayerNorm over the last axis of a rank-3 [1, L, C] tensor in FP32."""
        scale = self.const_fp32(weight, (1, 1, int(weight.size)))
        shift = self.const_fp32(bias, (1, 1, int(bias.size)))
        layer = self.network.add_normalization(self.cast(x, trt.float32), scale, shift, 1 << 2)
        layer.epsilon = float(eps)
        return layer.get_output(0)

    def linear_fp32_accum(
        self,
        x_fp32: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        name: str,
    ) -> trt.ITensor:
        """Store weight in work_trt, cast to FP32 before GEMM so projections never overflow."""
        w_work = self.const_work(weight, f"{name}.weight", (1, weight.shape[0], weight.shape[1]))
        w_fp32 = self.cast(w_work, trt.float32)
        out_fp32 = self.network.add_matrix_multiply(
            self.cast(x_fp32, trt.float32),
            trt.MatrixOperation.NONE,
            w_fp32,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if bias is not None:
            out_fp32 = self.add_fp32(out_fp32, self.const_fp32(bias, (1, 1, int(bias.size))))
        return out_fp32

    def linear(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None,
        name: str,
        out_dtype: trt.DataType = trt.float32,
    ) -> trt.ITensor:
        """Projection in compute_trt (fp16 GEMM and bias for fp16 builds), cast to out_dtype."""
        if self.compute_trt == trt.float32:
            return self.cast(self.linear_fp32_accum(x, weight, bias, name), out_dtype)
        w_work = self.const_work(weight, f"{name}.weight", (1, weight.shape[0], weight.shape[1]))
        out = self.network.add_matrix_multiply(
            self.cast(x, self.compute_trt),
            trt.MatrixOperation.NONE,
            w_work,
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if bias is not None:
            bias_work = self.const_work(bias, f"{name}.bias", (1, 1, int(bias.size)))
            out = self.network.add_elementwise(
                out, bias_work, trt.ElementWiseOperation.SUM
            ).get_output(0)
        return self.cast(out, out_dtype)


def _encoder_block(
    g: _Graph,
    hidden: trt.ITensor,
    weights: dict[str, np.ndarray],
    cfg: MgpstrBundleConfig,
    layer_idx: int,
) -> trt.ITensor:
    prefix = f"mgp_str.encoder.blocks.{layer_idx}"
    seq_len = cfg.sequence_length
    heads = cfg.num_attention_heads
    head_dim = cfg.head_dim
    c = cfg.hidden_size

    norm1 = g.layer_norm_fp32(
        hidden,
        weights[f"{prefix}.norm1.weight"],
        weights[f"{prefix}.norm1.bias"],
        cfg.layer_norm_eps,
    )
    qkv_bias = weights[f"{prefix}.attn.qkv.bias"] if cfg.qkv_bias else None
    # The attention runs in compute_trt: FP32 for fp32/bf16 builds, fp16 for fp16 builds.
    qkv = g.linear(
        norm1,
        weights[f"{prefix}.attn.qkv.weight"],
        qkv_bias,
        f"{prefix}.attn.qkv",
        g.compute_trt,
    )

    # [1, seq_len, 3 * C] -> [3, heads, seq_len, head_dim]
    split = g.network.add_shuffle(qkv)
    split.reshape_dims = (seq_len, 3, heads, head_dim)
    split.second_transpose = (1, 2, 0, 3)
    qkv_4d = split.get_output(0)

    def slice_part(idx: int) -> trt.ITensor:
        sliced = g.network.add_slice(
            qkv_4d, start=(idx, 0, 0, 0), shape=(1, heads, seq_len, head_dim), stride=(1, 1, 1, 1)
        ).get_output(0)
        shuf = g.network.add_shuffle(sliced)
        shuf.reshape_dims = (heads, seq_len, head_dim)
        return shuf.get_output(0)

    q = slice_part(0)
    k = slice_part(1)
    v = slice_part(2)

    # Pre-scale the query before Q @ K^T, then QK^T -> softmax -> PV in compute_trt.
    scale_np = np.array([[[head_dim**-0.5]]], dtype=np.float32)
    if g.compute_trt == trt.float16:
        scale_np = scale_np.astype(np.float16)
    scale = g.network.add_constant(scale_np.shape, g.trt_weights(scale_np)).get_output(0)
    q_scaled = g.network.add_elementwise(q, scale, trt.ElementWiseOperation.PROD).get_output(0)
    scores = g.network.add_matrix_multiply(
        q_scaled, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    softmax = g.network.add_softmax(scores)
    softmax.axes = 1 << 2
    probs = softmax.get_output(0)
    ctx_heads = g.network.add_matrix_multiply(
        probs, trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
    ).get_output(0)

    merge = g.network.add_shuffle(ctx_heads)
    merge.first_transpose = (1, 0, 2)
    merge.reshape_dims = (1, seq_len, c)
    attn_out = g.linear(
        merge.get_output(0),
        weights[f"{prefix}.attn.proj.weight"],
        weights[f"{prefix}.attn.proj.bias"],
        f"{prefix}.attn.proj",
    )
    hidden = g.add_fp32(hidden, attn_out)

    norm2 = g.layer_norm_fp32(
        hidden,
        weights[f"{prefix}.norm2.weight"],
        weights[f"{prefix}.norm2.bias"],
        cfg.layer_norm_eps,
    )
    fc1 = g.linear(
        norm2,
        weights[f"{prefix}.mlp.fc1.weight"],
        weights[f"{prefix}.mlp.fc1.bias"],
        f"{prefix}.mlp.fc1",
        g.compute_trt,
    )
    gelu = g.network.add_activation(fc1, trt.ActivationType.GELU_ERF).get_output(0)
    fc2 = g.linear(
        gelu,
        weights[f"{prefix}.mlp.fc2.weight"],
        weights[f"{prefix}.mlp.fc2.bias"],
        f"{prefix}.mlp.fc2",
    )
    return g.add_fp32(hidden, fc2)


def _grouped_1x1_conv_fp32(
    g: _Graph, x_fp32: trt.ITensor, weight: np.ndarray, seq_len: int, hidden_size: int, name: str
) -> trt.ITensor:
    """Exact Conv2d(C, C, kernel_size=(1, 1), groups=8, bias=False) on [1, L, C] in FP32."""
    group_dim = hidden_size // A3_GROUPS
    to_groups = g.network.add_shuffle(g.cast(x_fp32, trt.float32))
    to_groups.reshape_dims = (seq_len, A3_GROUPS, group_dim)
    to_groups.second_transpose = (1, 0, 2)  # [8, L, C//8]

    w_work = g.const_work(weight, name, (A3_GROUPS, group_dim, group_dim))
    w_fp32 = g.cast(w_work, trt.float32)
    grouped_out = g.network.add_matrix_multiply(
        to_groups.get_output(0), trt.MatrixOperation.NONE, w_fp32, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)

    from_groups = g.network.add_shuffle(grouped_out)
    from_groups.first_transpose = (1, 0, 2)
    from_groups.reshape_dims = (1, seq_len, hidden_size)
    return from_groups.get_output(0)


def _a3_and_head(
    g: _Graph,
    sequence_output: trt.ITensor,
    weights: dict[str, np.ndarray],
    cfg: MgpstrBundleConfig,
    a3_prefix: str,
    head_prefix: str,
) -> trt.ITensor:
    seq_len = cfg.sequence_length
    c = cfg.hidden_size
    max_tokens = cfg.max_token_length

    normed = g.layer_norm_fp32(
        sequence_output,
        weights[f"{a3_prefix}.token_norm.weight"],
        weights[f"{a3_prefix}.token_norm.bias"],
        cfg.layer_norm_eps,
    )
    learner_0 = _grouped_1x1_conv_fp32(
        g,
        normed,
        weights[f"{a3_prefix}.tokenLearner.0.weight"],
        seq_len,
        c,
        f"{a3_prefix}.tokenLearner.0.weight",
    )
    # tokenLearner.1: Conv2d(C, max_token_length, kernel_size=1, bias=False) -> [1, max_token_length, seq_len]
    w1_work = g.const_work(
        weights[f"{a3_prefix}.tokenLearner.1.weight"],
        f"{a3_prefix}.tokenLearner.1.weight",
        (1, max_tokens, c),
    )
    selected = g.network.add_matrix_multiply(
        g.cast(w1_work, trt.float32),
        trt.MatrixOperation.NONE,
        learner_0,
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)

    softmax = g.network.add_softmax(selected)
    softmax.axes = 1 << 2
    attentions = softmax.get_output(0)  # [1, max_token_length, seq_len] in FP32

    feat = _grouped_1x1_conv_fp32(
        g, normed, weights[f"{a3_prefix}.feat.weight"], seq_len, c, f"{a3_prefix}.feat.weight"
    )
    pooled = g.network.add_matrix_multiply(
        attentions, trt.MatrixOperation.NONE, feat, trt.MatrixOperation.NONE
    ).get_output(0)  # [1, max_token_length, C]
    a3_out = g.layer_norm_fp32(
        pooled,
        weights[f"{a3_prefix}.norm.weight"],
        weights[f"{a3_prefix}.norm.bias"],
        cfg.layer_norm_eps,
    )
    return g.linear(
        a3_out,
        weights[f"{head_prefix}.weight"],
        weights[f"{head_prefix}.bias"],
        head_prefix,
    )


def populate_network(
    network: trt.INetworkDefinition,
    weights: dict[str, np.ndarray],
    cfg: MgpstrBundleConfig,
    *,
    precision: str = "fp32",
) -> _Graph:
    """Populate a strongly typed INetworkDefinition and return the owning _Graph."""
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"mgp_str unsupported precision {precision!r}")
    g = _Graph(network, precision)
    pixels = network.add_input(
        "pixel_values", trt.float32, (1, cfg.num_channels, cfg.image_height, cfg.image_width)
    )

    proj_w = g.trt_weights(np.asarray(weights["mgp_str.embeddings.proj.weight"], dtype=np.float32))
    proj_b = g.trt_weights(np.asarray(weights["mgp_str.embeddings.proj.bias"], dtype=np.float32))
    conv = network.add_convolution_nd(
        pixels, cfg.hidden_size, (cfg.patch_height, cfg.patch_width), proj_w, proj_b
    )
    conv.stride_nd = (cfg.patch_height, cfg.patch_width)

    flat = network.add_shuffle(conv.get_output(0))
    flat.reshape_dims = (1, cfg.hidden_size, cfg.num_patches)
    flat.second_transpose = (0, 2, 1)

    cls_token = g.const_fp32(weights["mgp_str.embeddings.cls_token"], (1, 1, cfg.hidden_size))
    concat = network.add_concatenation([cls_token, flat.get_output(0)])
    concat.axis = 1
    pos_embed = g.const_fp32(
        weights["mgp_str.embeddings.pos_embed"], (1, cfg.sequence_length, cfg.hidden_size)
    )
    hidden = g.add_fp32(concat.get_output(0), pos_embed)

    for layer_idx in range(cfg.num_hidden_layers):
        hidden = _encoder_block(g, hidden, weights, cfg, layer_idx)

    for output_name, a3_prefix, head_prefix in (
        ("char_logits", "char_a3_module", "char_head"),
        ("bpe_logits", "bpe_a3_module", "bpe_head"),
        ("wp_logits", "wp_a3_module", "wp_head"),
    ):
        logits = _a3_and_head(g, hidden, weights, cfg, a3_prefix, head_prefix)
        logits.name = output_name
        network.mark_output(logits)

    want_inputs = [
        ("pixel_values", trt.float32, (1, cfg.num_channels, cfg.image_height, cfg.image_width))
    ]
    got_inputs = [
        (network.get_input(i).name, network.get_input(i).dtype, tuple(network.get_input(i).shape))
        for i in range(network.num_inputs)
    ]
    if got_inputs != want_inputs:
        raise RuntimeError(f"mgp_str populated network inputs {got_inputs} != {want_inputs}")
    want_outputs = [
        ("char_logits", trt.float32, (1, cfg.max_token_length, cfg.num_character_labels)),
        ("bpe_logits", trt.float32, (1, cfg.max_token_length, cfg.num_bpe_labels)),
        ("wp_logits", trt.float32, (1, cfg.max_token_length, cfg.num_wordpiece_labels)),
    ]
    got_outputs = [
        (
            network.get_output(i).name,
            network.get_output(i).dtype,
            tuple(network.get_output(i).shape),
        )
        for i in range(network.num_outputs)
    ]
    if got_outputs != want_outputs:
        raise RuntimeError(f"mgp_str populated network outputs {got_outputs} != {want_outputs}")
    return g


def configure_builder_options(builder: trt.Builder, *, precision: str) -> trt.IBuilderConfig:
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"mgp_str unsupported precision {precision!r}")
    options = builder.create_builder_config()
    if options is None:
        raise RuntimeError("mgp_str failed to create TensorRT BuilderConfig")
    options.builder_optimization_level = 3
    # Clear TF32 across all precisions: bf16 builds also run FP32 projections and attention, and
    # fp16 builds keep FP32 layer norms and $A^3$ token selection.
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    return options


def _validate_serialized_engine(
    plan_view: memoryview, logger: trt.ILogger, cfg: MgpstrBundleConfig
) -> None:
    runtime = trt.Runtime(logger)
    if runtime is None:
        raise RuntimeError("mgp_str failed to create TensorRT Runtime for plan validation")
    engine = runtime.deserialize_cuda_engine(plan_view)
    if engine is None:
        raise RuntimeError("mgp_str failed to deserialize compiled TensorRT plan")
    want = {
        "pixel_values": (
            trt.TensorIOMode.INPUT,
            trt.float32,
            (1, cfg.num_channels, cfg.image_height, cfg.image_width),
        ),
        "char_logits": (
            trt.TensorIOMode.OUTPUT,
            trt.float32,
            (1, cfg.max_token_length, cfg.num_character_labels),
        ),
        "bpe_logits": (
            trt.TensorIOMode.OUTPUT,
            trt.float32,
            (1, cfg.max_token_length, cfg.num_bpe_labels),
        ),
        "wp_logits": (
            trt.TensorIOMode.OUTPUT,
            trt.float32,
            (1, cfg.max_token_length, cfg.num_wordpiece_labels),
        ),
    }
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    if set(names) != set(want) or len(names) != len(want):
        raise RuntimeError(f"mgp_str compiled engine tensors {names} != {list(want)}")
    for name, (want_mode, want_dtype, want_shape) in want.items():
        got_mode = engine.get_tensor_mode(name)
        got_dtype = engine.get_tensor_dtype(name)
        got_shape = tuple(int(d) for d in engine.get_tensor_shape(name))
        if (got_mode, got_dtype, got_shape) != (want_mode, want_dtype, want_shape):
            raise RuntimeError(
                f"mgp_str compiled engine binding {name}={(got_mode, got_dtype, got_shape)} "
                f"!= {(want_mode, want_dtype, want_shape)}"
            )


def build_engine_buffer(
    weights: dict[str, np.ndarray],
    cfg: MgpstrBundleConfig,
    *,
    precision: str = "fp32",
    verbose: bool = False,
) -> trt.IHostMemory:
    """Build and validate the MGP-STR TensorRT engine without copying the host buffer."""
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(f"mgp_str unsupported precision {precision!r}")

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = configure_builder_options(builder, precision=precision)

    _keep_alive = populate_network(network, weights, cfg, precision=precision)
    plan = builder.build_serialized_network(network, options)
    del _keep_alive
    if plan is None:
        raise RuntimeError(f"mgp_str TensorRT engine build failed (precision={precision})")
    plan_view = memoryview(plan)
    max_plan_bytes = 4 << 30
    if plan_view.nbytes == 0 or plan_view.nbytes > max_plan_bytes:
        raise ValueError(
            f"mgp_str serialized TensorRT plan size {plan_view.nbytes} is out of bounds"
        )
    _validate_serialized_engine(plan_view, logger, cfg)
    return plan


def build_engine(
    weights: dict[str, np.ndarray],
    cfg: MgpstrBundleConfig,
    *,
    precision: str = "fp32",
    verbose: bool = False,
) -> bytes:
    """Build the strongly typed MGP-STR TensorRT engine."""
    plan = build_engine_buffer(weights, cfg, precision=precision, verbose=verbose)
    return bytes(memoryview(plan))
