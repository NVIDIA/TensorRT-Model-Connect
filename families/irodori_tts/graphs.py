# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure TensorRT INetworkDefinition graph builders for Irodori-TTS v5 Small."""

from __future__ import annotations

import math
from typing import Callable

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import DacvaeCodecConfig, IrodoriModelConfig, ModernBertBackboneConfig
from .weights import CheckpointReader

_MASK_PENALTY = -1e9
# Build precision -> TensorRT type of the DiT projections.
WORK_TYPES = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}
_NUMPY_TYPES = {trt.float16: np.float16, trt.bfloat16: ml_dtypes.bfloat16}
_WORKSPACE_BYTES = 4 << 30


class _Graph:
    """Strongly typed TensorRT network builder with owned weight buffers.

    Activations are FP32. With a 16-bit ``work`` type, ``linear`` casts its input to that type,
    multiplies by weights stored in that type and casts the product back to FP32 before the
    bias, so norms, attention, residual sums and every engine input and output stay FP32.
    """

    def __init__(self, *, verbose: bool = False, work: trt.DataType = trt.float32) -> None:
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        self.net = self.builder.create_network(flags)
        self._buffers: list[np.ndarray] = []
        self.work = work

    def const(self, array: np.ndarray, *, dtype: np.dtype | type = np.float32) -> trt.ITensor:
        buf = np.ascontiguousarray(array, dtype=dtype)
        self._buffers.append(buf)
        if buf.dtype == ml_dtypes.bfloat16:
            weights = trt.Weights(trt.bfloat16, buf.ctypes.data, buf.size)
        else:
            weights = trt.Weights(buf)
        return self.net.add_constant(buf.shape, weights).get_output(0)

    def scalar(self, value: float, *, rank: int = 1) -> trt.ITensor:
        shape = (1,) * rank
        return self.const(np.full(shape, value, dtype=np.float32), dtype=np.float32)

    def scalar_i32(self, value: int) -> trt.ITensor:
        buf = np.asarray(value, dtype=np.int32)
        self._buffers.append(buf)
        return self.net.add_constant((), trt.Weights(buf)).get_output(0)

    def elem(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.net.add_elementwise(a, b, op).get_output(0)

    def unary(self, x: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.net.add_unary(x, op).get_output(0)

    def act(self, x: trt.ITensor, kind: trt.ActivationType) -> trt.ITensor:
        return self.net.add_activation(x, kind).get_output(0)

    def silu(self, x: trt.ITensor) -> trt.ITensor:
        return self.elem(x, self.act(x, trt.ActivationType.SIGMOID), trt.ElementWiseOperation.PROD)

    def gelu_erf(self, x: trt.ITensor) -> trt.ITensor:
        rank = len(x.shape)
        inv_sqrt2 = self.scalar(1.0 / math.sqrt(2.0), rank=rank)
        one = self.scalar(1.0, rank=rank)
        half = self.scalar(0.5, rank=rank)
        erf_val = self.unary(
            self.elem(x, inv_sqrt2, trt.ElementWiseOperation.PROD), trt.UnaryOperation.ERF
        )
        return self.elem(
            self.elem(half, x, trt.ElementWiseOperation.PROD),
            self.elem(one, erf_val, trt.ElementWiseOperation.SUM),
            trt.ElementWiseOperation.PROD,
        )

    def linear(
        self, x: trt.ITensor, weight: np.ndarray, bias: np.ndarray | None = None
    ) -> trt.ITensor:
        """Apply ``x @ weight.T (+ bias)`` for 2D ``(B, K)`` or 3D ``(B, S, K)`` inputs."""
        rank = len(x.shape)
        w = np.ascontiguousarray(weight, dtype=np.float32)
        if rank == 3:
            w = w[None, :, :]
        elif rank != 2:
            raise ValueError(f"Unsupported linear input rank {rank}")
        if self.work == trt.float32:
            w_t = self.const(w)
        else:
            x = self.net.add_cast(x, self.work).get_output(0)
            w_t = self.const(w, dtype=_NUMPY_TYPES[self.work])
        out = self.net.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, w_t, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if self.work != trt.float32:
            out = self.net.add_cast(out, trt.float32).get_output(0)
        if bias is not None:
            b_shape = (1,) * (rank - 1) + (int(bias.shape[0]),)
            out = self.elem(out, self.const(bias.reshape(b_shape)), trt.ElementWiseOperation.SUM)
        return out

    def rmsnorm(self, x: trt.ITensor, weight: np.ndarray | None, eps: float) -> trt.ITensor:
        """Root-mean-square normalization over the last axis."""
        rank = len(x.shape)
        last_axis_mask = 1 << (rank - 1)
        sq = self.elem(x, x, trt.ElementWiseOperation.PROD)
        mean_sq = self.net.add_reduce(
            sq, trt.ReduceOperation.AVG, last_axis_mask, keep_dims=True
        ).get_output(0)
        inv_rms = self.unary(
            self.elem(mean_sq, self.scalar(eps, rank=rank), trt.ElementWiseOperation.SUM),
            trt.UnaryOperation.SQRT,
        )
        normed = self.elem(x, inv_rms, trt.ElementWiseOperation.DIV)
        if weight is None:
            return normed
        w = np.ascontiguousarray(weight, dtype=np.float32)
        if w.ndim == 1:
            w_shape = (1,) * (rank - 1) + (int(w.shape[0]),)
            return self.elem(normed, self.const(w.reshape(w_shape)), trt.ElementWiseOperation.PROD)
        if w.ndim == 2 and rank == 4:
            # Per-head weight [H, D] applied to [B, H, S, D].
            w_shape = (1, int(w.shape[0]), 1, int(w.shape[1]))
            return self.elem(normed, self.const(w.reshape(w_shape)), trt.ElementWiseOperation.PROD)
        raise ValueError(f"Incompatible RMSNorm weight shape {w.shape} for input rank {rank}")

    def layernorm_no_bias(self, x: trt.ITensor, weight: np.ndarray, eps: float) -> trt.ITensor:
        """Zero-bias LayerNorm over the last axis (ModernBERT convention)."""
        rank = len(x.shape)
        last_axis_mask = 1 << (rank - 1)
        mean = self.net.add_reduce(
            x, trt.ReduceOperation.AVG, last_axis_mask, keep_dims=True
        ).get_output(0)
        centered = self.elem(x, mean, trt.ElementWiseOperation.SUB)
        var = self.net.add_reduce(
            self.elem(centered, centered, trt.ElementWiseOperation.PROD),
            trt.ReduceOperation.AVG,
            last_axis_mask,
            keep_dims=True,
        ).get_output(0)
        std = self.unary(
            self.elem(var, self.scalar(eps, rank=rank), trt.ElementWiseOperation.SUM),
            trt.UnaryOperation.SQRT,
        )
        normed = self.elem(centered, std, trt.ElementWiseOperation.DIV)
        w_shape = (1,) * (rank - 1) + (int(weight.shape[0]),)
        return self.elem(normed, self.const(weight.reshape(w_shape)), trt.ElementWiseOperation.PROD)

    def swiglu(self, x: trt.ITensor, w1: np.ndarray, w2: np.ndarray, w3: np.ndarray) -> trt.ITensor:
        gate = self.silu(self.linear(x, w1))
        up = self.linear(x, w3)
        return self.linear(self.elem(gate, up, trt.ElementWiseOperation.PROD), w2)

    def to_heads(self, x: trt.ITensor, num_heads: int, head_dim: int) -> trt.ITensor:
        """Reshape ``(B, S, H * D)`` -> ``(B, H, S, D)``."""
        shuf = self.net.add_shuffle(x)
        shuf.reshape_dims = (0, 0, num_heads, head_dim)
        shuf.second_transpose = trt.Permutation([0, 2, 1, 3])
        return shuf.get_output(0)

    def from_heads(self, x: trt.ITensor, hidden_dim: int) -> trt.ITensor:
        """Reshape ``(B, H, S, D)`` -> ``(B, S, H * D)``."""
        shuf = self.net.add_shuffle(x)
        shuf.first_transpose = trt.Permutation([0, 2, 1, 3])
        shuf.reshape_dims = (0, 0, hidden_dim)
        return shuf.get_output(0)

    def attention(
        self,
        q: trt.ITensor,
        k: trt.ITensor,
        v: trt.ITensor,
        head_dim: int,
        mask: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """Scaled dot-product attention via native ``IAttention(decomposable=True)``."""
        scale = self.scalar(1.0 / math.sqrt(float(head_dim)), rank=4)
        q_scaled = self.elem(q, scale, trt.ElementWiseOperation.PROD)
        layer = self.net.add_attention(
            q_scaled, k, v, trt.AttentionNormalizationOp.SOFTMAX, causal=False
        )
        layer.decomposable = True
        if mask is not None:
            layer.mask = mask
        return layer.get_output(0)

    def dim_size(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        """Return a 1D ``[1]`` int64 shape tensor containing ``tensor.shape[axis]``."""
        shape = self.net.add_shape(tensor).get_output(0)
        idx = self.const(np.array([axis], dtype=np.int32), dtype=np.int32)
        return self.net.add_gather(shape, idx, axis=0).get_output(0)

    def rope_slice(
        self,
        cos_full: trt.ITensor,
        sin_full: trt.ITensor,
        seq_len_1d: trt.ITensor,
        half_dim: int,
        batch_1d: trt.ITensor | None = None,
    ) -> tuple[trt.ITensor, trt.ITensor]:
        """Slice ``(1, max_seq, D/2)`` RoPE tables to ``(B, S, D/2)``."""
        batch = (
            batch_1d
            if batch_1d is not None
            else self.const(np.array([1], dtype=np.int64), dtype=np.int64)
        )
        half = self.const(np.array([half_dim], dtype=np.int64), dtype=np.int64)
        shape = self.net.add_concatenation([batch, seq_len_1d, half]).get_output(0)
        b_stride = 0 if batch_1d is not None else 1
        cos_sl = self.net.add_slice(cos_full, (0, 0, 0), (1, 1, half_dim), (b_stride, 1, 1))
        cos_sl.set_input(2, shape)
        sin_sl = self.net.add_slice(sin_full, (0, 0, 0), (1, 1, half_dim), (b_stride, 1, 1))
        sin_sl.set_input(2, shape)
        return cos_sl.get_output(0), sin_sl.get_output(0)

    def snake1d(self, x: trt.ITensor, alpha: np.ndarray) -> trt.ITensor:
        """DACVAE Snake1d on 4D ``(1, C, 1, L)``: ``x + sin(alpha * x)^2 / (alpha + 1e-9)``."""
        a = np.ascontiguousarray(alpha, dtype=np.float32).reshape(1, -1, 1, 1)
        inv = np.ascontiguousarray(1.0 / (a.astype(np.float64) + 1e-9), dtype=np.float32)
        ax = self.elem(x, self.const(a), trt.ElementWiseOperation.PROD)
        s = self.unary(ax, trt.UnaryOperation.SIN)
        s2 = self.elem(s, s, trt.ElementWiseOperation.PROD)
        scaled = self.elem(s2, self.const(inv), trt.ElementWiseOperation.PROD)
        return self.elem(x, scaled, trt.ElementWiseOperation.SUM)

    def conv1d(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        *,
        stride: int = 1,
        dilation: int = 1,
        padding: int = 0,
    ) -> trt.ITensor:
        """1D convolution lowered on 4D ``(N, C, 1, L)``."""
        w = np.ascontiguousarray(weight, dtype=np.float32)
        b = np.ascontiguousarray(bias, dtype=np.float32)
        w4 = np.ascontiguousarray(w[:, :, None, :])
        self._buffers.append(w4)
        self._buffers.append(b)
        layer = self.net.add_convolution_nd(
            x, int(w.shape[0]), (1, int(w.shape[2])), trt.Weights(w4), trt.Weights(b)
        )
        layer.stride_nd = (1, stride)
        layer.dilation_nd = (1, dilation)
        layer.padding_nd = (0, padding)
        return layer.get_output(0)

    def conv_transpose1d(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        *,
        stride: int,
        padding: int,
    ) -> trt.ITensor:
        """1D transposed convolution lowered on 4D ``(N, C, 1, L)``."""
        w = np.ascontiguousarray(weight, dtype=np.float32)
        b = np.ascontiguousarray(bias, dtype=np.float32)
        w4 = np.ascontiguousarray(w[:, :, None, :])
        self._buffers.append(w4)
        self._buffers.append(b)
        layer = self.net.add_deconvolution_nd(
            x, int(w.shape[1]), (1, int(w.shape[2])), trt.Weights(w4), trt.Weights(b)
        )
        layer.stride_nd = (1, stride)
        layer.padding_nd = (0, padding)
        return layer.get_output(0)

    def build(
        self,
        profiles: dict[str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]],
        *,
        opt_level: int = 3,
        expected_min_outputs: dict[str, tuple[int, ...]] | None = None,
        expected_max_outputs: dict[str, tuple[int, ...]] | None = None,
    ) -> bytes:
        config = self.builder.create_builder_config()
        config.builder_optimization_level = opt_level
        config.clear_flag(trt.BuilderFlag.TF32)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, _WORKSPACE_BYTES)
        if profiles:
            profile = self.builder.create_optimization_profile()
            for name, (mn, opt, mx) in profiles.items():
                profile.set_shape(name, mn, opt, mx)
            if config.add_optimization_profile(profile) < 0:
                raise RuntimeError("Irodori-TTS could not register optimization profile")
        plan = self.builder.build_serialized_network(self.net, config)
        if plan is None:
            raise RuntimeError("Irodori-TTS TensorRT engine build failed")
        plan_bytes = bytes(plan)
        if expected_min_outputs or expected_max_outputs:
            runtime = trt.Runtime(self.logger)
            engine = runtime.deserialize_cuda_engine(plan_bytes)
            if engine is None:
                raise RuntimeError("Irodori-TTS failed to deserialize built engine for validation")
            ctx = engine.create_execution_context(
                trt.ExecutionContextAllocationStrategy.USER_MANAGED
            )
            if ctx is None:
                raise RuntimeError("Irodori-TTS failed to create validation execution context")
            for idx, expected in ((0, expected_min_outputs), (2, expected_max_outputs)):
                if not expected:
                    continue
                for name, bounds in profiles.items():
                    if not ctx.set_input_shape(name, bounds[idx]):
                        raise RuntimeError(
                            f"Irodori-TTS validation failed to set input shape {name}={bounds[idx]}"
                        )
                for out_name, exp_shape in expected.items():
                    actual = tuple(int(d) for d in ctx.get_tensor_shape(out_name))
                    if actual != exp_shape:
                        raise RuntimeError(
                            f"Irodori-TTS output {out_name!r} resolved to {actual}, expected {exp_shape}"
                        )
        return plan_bytes


def _make_rope_tables(max_seq: int, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
        positions = np.arange(max_seq, dtype=np.float64)[:, None]
        angles = positions * inv_freq[None, :]
        cos = np.cos(angles).astype(np.float32)[None, :, :]
        sin = np.sin(angles).astype(np.float32)[None, :, :]
    if not (
        np.isfinite(inv_freq).all()
        and np.isfinite(angles).all()
        and np.isfinite(cos).all()
        and np.isfinite(sin).all()
    ):
        raise ValueError(f"Non-finite RoPE table generated for theta={theta}, head_dim={head_dim}")
    return cos, sin


def _add_modernbert_backbone(
    g: _Graph,
    get_w: Callable[[str], np.ndarray],
    has_w: Callable[[str], bool],
    prefix: str,
    cfg: ModernBertBackboneConfig,
    input_ids: trt.ITensor,
    attention_mask: trt.ITensor,
    max_seq: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Build the 25-layer ModernBERT backbone returning ``(state, mask_3d)``."""
    hidden = cfg.hidden_size
    num_heads = cfg.num_attention_heads
    head_dim = cfg.head_dim
    eps = cfg.norm_eps

    seq_len_1d = g.dim_size(input_ids, 1)
    mask_f = g.net.add_cast(attention_mask, trt.float32).get_output(0)
    mask_3d_shuf = g.net.add_shuffle(mask_f)
    mask_3d_shuf.reshape_dims = (1, -1, 1)
    mask_3d = mask_3d_shuf.get_output(0)

    # Additive padding mask: [1, 1, 1, S], 0 for valid tokens and _MASK_PENALTY for pad.
    key_valid_shuf = g.net.add_shuffle(mask_f)
    key_valid_shuf.reshape_dims = (1, 1, 1, -1)
    key_valid_4d = key_valid_shuf.get_output(0)
    full_has_valid = g.net.add_reduce(
        key_valid_4d, trt.ReduceOperation.MAX, 1 << 3, True
    ).get_output(0)
    inv_mask = g.elem(g.scalar(1.0, rank=2), mask_f, trt.ElementWiseOperation.SUB)
    pad_pen = g.elem(inv_mask, g.scalar(_MASK_PENALTY, rank=2), trt.ElementWiseOperation.PROD)
    pad_shuf = g.net.add_shuffle(pad_pen)
    pad_shuf.reshape_dims = (1, 1, 1, -1)
    pad_mask_4d = pad_shuf.get_output(0)

    # Bidirectional local window mask: |row - col| <= local_attention // 2.
    sliding_mask_4d = None
    sliding_has_valid = None
    if any(lt in {"sliding_attention", "local_attention"} for lt in cfg.layer_types):
        all_pos = g.const(np.arange(max_seq, dtype=np.int32), dtype=np.int32)
        pos_sl = g.net.add_slice(all_pos, (0,), (1,), (1,))
        pos_sl.set_input(2, seq_len_1d)
        pos = pos_sl.get_output(0)
        rows = g.net.add_shuffle(pos)
        rows.reshape_dims = (1, 1, -1, 1)
        cols = g.net.add_shuffle(pos)
        cols.reshape_dims = (1, 1, 1, -1)
        diff = g.elem(rows.get_output(0), cols.get_output(0), trt.ElementWiseOperation.SUB)
        dist = g.unary(diff, trt.UnaryOperation.ABS)
        limit = g.const(
            np.array([[[[cfg.local_attention // 2 + 1]]]], dtype=np.int32), dtype=np.int32
        )
        allowed = g.elem(dist, limit, trt.ElementWiseOperation.LESS)
        local_mask = g.net.add_select(
            allowed, g.scalar(0.0, rank=4), g.scalar(_MASK_PENALTY, rank=4)
        ).get_output(0)
        sliding_mask_4d = g.elem(local_mask, pad_mask_4d, trt.ElementWiseOperation.SUM)
        local_valid = g.net.add_select(
            allowed, g.scalar(1.0, rank=4), g.scalar(0.0, rank=4)
        ).get_output(0)
        sliding_valid = g.elem(local_valid, key_valid_4d, trt.ElementWiseOperation.PROD)
        sliding_has_valid = g.net.add_reduce(
            sliding_valid, trt.ReduceOperation.MAX, 1 << 3, True
        ).get_output(0)

    # Precomputed RoPE tables sliced to [1, S, head_dim // 2].
    rope_slices: dict[float, tuple[trt.ITensor, trt.ITensor]] = {}
    for theta in {cfg.full_rope_theta, cfg.sliding_rope_theta}:
        cos_np, sin_np = _make_rope_tables(max_seq, head_dim, theta)
        rope_slices[theta] = g.rope_slice(
            g.const(cos_np), g.const(sin_np), seq_len_1d, head_dim // 2
        )

    # Word embedding + embedding LayerNorm.
    embed_table = g.const(get_w(f"{prefix}.embeddings.tok_embeddings.weight"))
    emb = g.net.add_gather(embed_table, input_ids, axis=0).get_output(0)
    h = g.layernorm_no_bias(emb, get_w(f"{prefix}.embeddings.norm.weight"), eps)

    for layer_idx in range(cfg.num_hidden_layers):
        lp = f"{prefix}.layers.{layer_idx}"
        lt = cfg.layer_types[layer_idx]
        if lt in {"full_attention", "global_attention"}:
            cos_3d, sin_3d = rope_slices[cfg.full_rope_theta]
            layer_mask = pad_mask_4d
            layer_has_valid = full_has_valid
        else:
            cos_3d, sin_3d = rope_slices[cfg.sliding_rope_theta]
            layer_mask = sliding_mask_4d
            layer_has_valid = sliding_has_valid

        attn_in = (
            h if layer_idx == 0 else g.layernorm_no_bias(h, get_w(f"{lp}.attn_norm.weight"), eps)
        )
        wqkv = get_w(f"{lp}.attn.Wqkv.weight")
        w_q, w_k, w_v = np.split(wqkv, 3, axis=0)
        q = g.to_heads(g.linear(attn_in, w_q), num_heads, head_dim)
        k = g.to_heads(g.linear(attn_in, w_k), num_heads, head_dim)
        v = g.to_heads(g.linear(attn_in, w_v), num_heads, head_dim)

        q = g.net.add_rotary_embedding(q, cos_3d, sin_3d, False, head_dim).get_output(0)
        k = g.net.add_rotary_embedding(k, cos_3d, sin_3d, False, head_dim).get_output(0)

        attn_raw = g.attention(q, k, v, head_dim, mask=layer_mask)
        attn_masked = g.elem(attn_raw, layer_has_valid, trt.ElementWiseOperation.PROD)
        attn_ctx = g.from_heads(attn_masked, hidden)
        attn_out = g.linear(attn_ctx, get_w(f"{lp}.attn.Wo.weight"))
        h = g.elem(h, attn_out, trt.ElementWiseOperation.SUM)

        mlp_in = g.layernorm_no_bias(h, get_w(f"{lp}.mlp_norm.weight"), eps)
        wi = get_w(f"{lp}.mlp.Wi.weight")
        w_inp, w_gate = np.split(wi, 2, axis=0)
        mlp_act = g.elem(
            g.gelu_erf(g.linear(mlp_in, w_inp)),
            g.linear(mlp_in, w_gate),
            trt.ElementWiseOperation.PROD,
        )
        mlp_out = g.linear(mlp_act, get_w(f"{lp}.mlp.Wo.weight"))
        h = g.elem(h, mlp_out, trt.ElementWiseOperation.SUM)

    h = g.layernorm_no_bias(h, get_w(f"{prefix}.final_norm.weight"), eps)
    h = g.elem(h, mask_3d, trt.ElementWiseOperation.PROD)
    return h, mask_3d


def _add_condition_projector(
    g: _Graph,
    get_w: Callable[[str], np.ndarray],
    proj_prefix: str,
    norm_prefix: str,
    state: trt.ITensor,
    mask_3d: trt.ITensor,
    norm_eps: float,
) -> trt.ITensor:
    """Apply ``PretrainedConditionProjector`` + output ``RMSNorm``."""
    projected = g.linear(
        state, get_w(f"{proj_prefix}.projector.weight"), get_w(f"{proj_prefix}.projector.bias")
    )
    res = g.rmsnorm(state, get_w(f"{proj_prefix}.residual_norm.weight"), norm_eps)
    res = g.silu(
        g.linear(
            res,
            get_w(f"{proj_prefix}.residual_up.weight"),
            get_w(f"{proj_prefix}.residual_up.bias"),
        )
    )
    res = g.linear(
        res,
        get_w(f"{proj_prefix}.residual_down.weight"),
        get_w(f"{proj_prefix}.residual_down.bias"),
    )
    out = g.elem(
        g.elem(projected, res, trt.ElementWiseOperation.SUM),
        mask_3d,
        trt.ElementWiseOperation.PROD,
    )
    return g.rmsnorm(out, get_w(f"{norm_prefix}.weight"), norm_eps)


def build_text_encoder_engine(
    reader: CheckpointReader,
    model_cfg: IrodoriModelConfig,
    backbone_cfg: ModernBertBackboneConfig,
    *,
    max_text_len: int,
    verbose: bool = False,
) -> bytes:
    """Build ``text_encoder.plan``: ModernBERT text backbone + projector + text_norm."""
    g = _Graph(verbose=verbose)
    input_ids = g.net.add_input("input_ids", trt.int32, (1, -1))
    attention_mask = g.net.add_input("attention_mask", trt.int32, (1, -1))
    state, mask_3d = _add_modernbert_backbone(
        g,
        reader.get_f32,
        reader.has,
        "pretrained_text_backbone.backbone",
        backbone_cfg,
        input_ids,
        attention_mask,
        max_text_len,
    )
    out = _add_condition_projector(
        g, reader.get_f32, "text_encoder", "text_norm", state, mask_3d, model_cfg.norm_eps
    )
    out.name = "text_states"
    g.net.mark_output(out)
    opt_seq = min(32, max_text_len)
    return g.build(
        {
            "input_ids": ((1, 1), (1, opt_seq), (1, max_text_len)),
            "attention_mask": ((1, 1), (1, opt_seq), (1, max_text_len)),
        },
        opt_level=1,
        expected_min_outputs={"text_states": (1, 1, model_cfg.text_dim)},
        expected_max_outputs={"text_states": (1, max_text_len, model_cfg.text_dim)},
    )


def build_caption_encoder_engine(
    reader: CheckpointReader,
    model_cfg: IrodoriModelConfig,
    backbone_cfg: ModernBertBackboneConfig,
    *,
    max_caption_len: int,
    verbose: bool = False,
) -> bytes:
    """Build ``caption_encoder.plan`` sharing one ModernBERT backbone for voice & style heads."""
    g = _Graph(verbose=verbose)
    input_ids = g.net.add_input("input_ids", trt.int32, (1, -1))
    attention_mask = g.net.add_input("attention_mask", trt.int32, (1, -1))
    state, mask_3d = _add_modernbert_backbone(
        g,
        reader.get_f32,
        reader.has,
        "pretrained_caption_backbone.backbone",
        backbone_cfg,
        input_ids,
        attention_mask,
        max_caption_len,
    )
    voice = _add_condition_projector(
        g, reader.get_f32, "caption_encoder", "caption_norm", state, mask_3d, model_cfg.norm_eps
    )
    style = _add_condition_projector(
        g, reader.get_f32, "style_encoder", "style_norm", state, mask_3d, model_cfg.norm_eps
    )
    voice.name = "voice_states"
    style.name = "style_states"
    g.net.mark_output(voice)
    g.net.mark_output(style)
    opt_seq = min(32, max_caption_len)
    return g.build(
        {
            "input_ids": ((1, 1), (1, opt_seq), (1, max_caption_len)),
            "attention_mask": ((1, 1), (1, opt_seq), (1, max_caption_len)),
        },
        opt_level=1,
        expected_min_outputs={
            "voice_states": (1, 1, model_cfg.caption_dim),
            "style_states": (1, 1, model_cfg.caption_dim),
        },
        expected_max_outputs={
            "voice_states": (1, max_caption_len, model_cfg.caption_dim),
            "style_states": (1, max_caption_len, model_cfg.caption_dim),
        },
    )


def build_duration_predictor_engine(
    reader: CheckpointReader,
    model_cfg: IrodoriModelConfig,
    *,
    max_text_len: int,
    verbose: bool = False,
) -> bytes:
    """Build ``duration_predictor.plan`` returning hidden states, token logits and scope rates."""
    g = _Graph(verbose=verbose)
    dp = "duration_predictor"
    hidden_dim = model_cfg.duration_hidden_dim
    eps = model_cfg.norm_eps

    text_states = g.net.add_input("text_states", trt.float32, (1, -1, model_cfg.text_dim))
    voice_vec = g.net.add_input("voice_vec", trt.float32, (1, model_cfg.caption_dim))
    style_vec = g.net.add_input("style_vec", trt.float32, (1, model_cfg.caption_dim))

    null_speaker = g.const(reader.get_f32(f"{dp}.null_speaker").reshape(1, model_cfg.speaker_dim))
    silu_speaker = g.silu(null_speaker)
    silu_voice = g.silu(voice_vec)
    silu_style = g.silu(style_vec)

    h = g.linear(
        text_states,
        reader.get_f32(f"{dp}.token_input_proj.weight"),
        reader.get_f32(f"{dp}.token_input_proj.bias"),
    )

    for idx in range(model_cfg.duration_layers):
        bp = f"{dp}.token_blocks.{idx}"
        mod = g.linear(
            silu_speaker,
            reader.get_f32(f"{bp}.modulation.weight"),
            reader.get_f32(f"{bp}.modulation.bias"),
        )
        mod = g.elem(
            mod,
            g.linear(silu_voice, reader.get_f32(f"{bp}.voice_modulation.weight")),
            trt.ElementWiseOperation.SUM,
        )
        mod = g.elem(
            mod,
            g.linear(silu_style, reader.get_f32(f"{bp}.style_modulation.weight")),
            trt.ElementWiseOperation.SUM,
        )
        mod_3d = g.net.add_shuffle(mod)
        mod_3d.reshape_dims = (1, 1, 3 * hidden_dim)
        m = mod_3d.get_output(0)
        shift = g.net.add_slice(m, (0, 0, 0), (1, 1, hidden_dim), (1, 1, 1)).get_output(0)
        scale = g.net.add_slice(m, (0, 0, hidden_dim), (1, 1, hidden_dim), (1, 1, 1)).get_output(0)
        gate = g.net.add_slice(m, (0, 0, 2 * hidden_dim), (1, 1, hidden_dim), (1, 1, 1)).get_output(
            0
        )

        hn = g.rmsnorm(h, reader.get_f32(f"{bp}.norm.weight"), eps)
        hn = g.elem(
            g.elem(
                hn,
                g.elem(g.scalar(1.0, rank=3), scale, trt.ElementWiseOperation.SUM),
                trt.ElementWiseOperation.PROD,
            ),
            shift,
            trt.ElementWiseOperation.SUM,
        )
        mlp_out = g.swiglu(
            hn,
            reader.get_f32(f"{bp}.mlp.w1.weight"),
            reader.get_f32(f"{bp}.mlp.w2.weight"),
            reader.get_f32(f"{bp}.mlp.w3.weight"),
        )
        gated = g.elem(g.act(gate, trt.ActivationType.TANH), mlp_out, trt.ElementWiseOperation.PROD)
        h = g.elem(h, gated, trt.ElementWiseOperation.SUM)

    tok_h = g.rmsnorm(h, reader.get_f32(f"{dp}.token_out_norm.weight"), eps)
    tok_raw = g.linear(
        tok_h,
        reader.get_f32(f"{dp}.token_out_proj.weight"),
        reader.get_f32(f"{dp}.token_out_proj.bias"),
    )
    tok_sq = g.net.add_shuffle(tok_raw)
    tok_sq.reshape_dims = (1, -1)
    token_logits = tok_sq.get_output(0)

    scope_h = g.rmsnorm(h, reader.get_f32(f"{dp}.scope_rate_norm.weight"), eps)
    scope_raw = g.linear(
        scope_h,
        reader.get_f32(f"{dp}.scope_rate_out_proj.weight"),
        reader.get_f32(f"{dp}.scope_rate_out_proj.bias"),
    )
    scope_sq = g.net.add_shuffle(scope_raw)
    scope_sq.reshape_dims = (1, -1)
    scope_alpha = scope_sq.get_output(0)

    h.name = "hidden"
    token_logits.name = "token_logits"
    scope_alpha.name = "scope_alpha"
    g.net.mark_output(h)
    g.net.mark_output(token_logits)
    g.net.mark_output(scope_alpha)
    opt_seq = min(32, max_text_len)
    return g.build(
        {
            "text_states": (
                (1, 1, model_cfg.text_dim),
                (1, opt_seq, model_cfg.text_dim),
                (1, max_text_len, model_cfg.text_dim),
            ),
            "voice_vec": (
                (1, model_cfg.caption_dim),
                (1, model_cfg.caption_dim),
                (1, model_cfg.caption_dim),
            ),
            "style_vec": (
                (1, model_cfg.caption_dim),
                (1, model_cfg.caption_dim),
                (1, model_cfg.caption_dim),
            ),
        },
        opt_level=3,
        expected_min_outputs={
            "hidden": (1, 1, model_cfg.duration_hidden_dim),
            "token_logits": (1, 1),
            "scope_alpha": (1, 1),
        },
        expected_max_outputs={
            "hidden": (1, max_text_len, model_cfg.duration_hidden_dim),
            "token_logits": (1, max_text_len),
            "scope_alpha": (1, max_text_len),
        },
    )


def build_context_proj_engine(
    reader: CheckpointReader,
    model_cfg: IrodoriModelConfig,
    *,
    max_text_len: int,
    max_voice_len: int,
    max_style_len: int,
    verbose: bool = False,
) -> bytes:
    """Build ``context_proj.plan`` precomputing per-layer text, voice, and style KV caches."""
    g = _Graph(verbose=verbose)
    num_heads = model_cfg.num_heads
    head_dim = model_cfg.head_dim
    eps = model_cfg.norm_eps

    inputs = {
        "text": g.net.add_input("text_states", trt.float32, (1, -1, model_cfg.text_dim)),
        "voice": g.net.add_input("voice_states", trt.float32, (1, -1, model_cfg.caption_dim)),
        "style": g.net.add_input("style_states", trt.float32, (1, -1, model_cfg.caption_dim)),
    }

    for cond_name, state in inputs.items():
        ks: list[trt.ITensor] = []
        vs: list[trt.ITensor] = []
        for layer_idx in range(model_cfg.num_layers):
            ap = f"blocks.{layer_idx}.attention"
            k = g.to_heads(
                g.linear(state, reader.get_f32(f"{ap}.wk_{cond_name}.weight")), num_heads, head_dim
            )
            k = g.rmsnorm(k, reader.get_f32(f"{ap}.k_norm.weight"), eps)
            v = g.to_heads(
                g.linear(state, reader.get_f32(f"{ap}.wv_{cond_name}.weight")), num_heads, head_dim
            )
            ks.append(k)
            vs.append(v)
        k_cat = g.net.add_concatenation(ks)
        k_cat.axis = 0
        k_out = k_cat.get_output(0)
        k_out.name = f"{cond_name}_k"
        v_cat = g.net.add_concatenation(vs)
        v_cat.axis = 0
        v_out = v_cat.get_output(0)
        v_out.name = f"{cond_name}_v"
        g.net.mark_output(k_out)
        g.net.mark_output(v_out)

    return g.build(
        {
            "text_states": (
                (1, 1, model_cfg.text_dim),
                (1, min(32, max_text_len), model_cfg.text_dim),
                (1, max_text_len, model_cfg.text_dim),
            ),
            "voice_states": (
                (1, 1, model_cfg.caption_dim),
                (1, min(16, max_voice_len), model_cfg.caption_dim),
                (1, max_voice_len, model_cfg.caption_dim),
            ),
            "style_states": (
                (1, 1, model_cfg.caption_dim),
                (1, min(16, max_style_len), model_cfg.caption_dim),
                (1, max_style_len, model_cfg.caption_dim),
            ),
        },
        opt_level=3,
        expected_min_outputs={
            "text_k": (model_cfg.num_layers, num_heads, 1, head_dim),
            "text_v": (model_cfg.num_layers, num_heads, 1, head_dim),
            "voice_k": (model_cfg.num_layers, num_heads, 1, head_dim),
            "voice_v": (model_cfg.num_layers, num_heads, 1, head_dim),
            "style_k": (model_cfg.num_layers, num_heads, 1, head_dim),
            "style_v": (model_cfg.num_layers, num_heads, 1, head_dim),
        },
        expected_max_outputs={
            "text_k": (model_cfg.num_layers, num_heads, max_text_len, head_dim),
            "text_v": (model_cfg.num_layers, num_heads, max_text_len, head_dim),
            "voice_k": (model_cfg.num_layers, num_heads, max_voice_len, head_dim),
            "voice_v": (model_cfg.num_layers, num_heads, max_voice_len, head_dim),
            "style_k": (model_cfg.num_layers, num_heads, max_style_len, head_dim),
            "style_v": (model_cfg.num_layers, num_heads, max_style_len, head_dim),
        },
    )


def _add_low_rank_adaln(
    g: _Graph,
    reader: CheckpointReader,
    prefix: str,
    x: trt.ITensor,
    shift_base: trt.ITensor,
    scale_base: trt.ITensor,
    gate_base: trt.ITensor,
    eps: float,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Echo-style ``LowRankAdaLN`` returning ``(modulated_x, tanh_gate)``."""

    def _refine(base: trt.ITensor, kind: str) -> trt.ITensor:
        low = g.linear(g.silu(base), reader.get_f32(f"{prefix}.{kind}_down.weight"))
        delta = g.linear(
            low,
            reader.get_f32(f"{prefix}.{kind}_up.weight"),
            reader.get_f32(f"{prefix}.{kind}_up.bias"),
        )
        return g.elem(base, delta, trt.ElementWiseOperation.SUM)

    shift = _refine(shift_base, "shift")
    scale = _refine(scale_base, "scale")
    gate = _refine(gate_base, "gate")

    normed = g.rmsnorm(x, None, eps)
    modulated = g.elem(
        g.elem(
            normed,
            g.elem(g.scalar(1.0, rank=3), scale, trt.ElementWiseOperation.SUM),
            trt.ElementWiseOperation.PROD,
        ),
        shift,
        trt.ElementWiseOperation.SUM,
    )
    return modulated, g.act(gate, trt.ActivationType.TANH)


def _add_half_rotary(
    g: _Graph,
    x: trt.ITensor,
    cos_3d: trt.ITensor,
    sin_3d: trt.ITensor,
    half_shape: trt.ITensor,
    half_heads: int,
    head_dim: int,
) -> trt.ITensor:
    """Apply interleaved RoPE to the first ``half_heads`` heads; leave the remaining heads unchanged."""
    rot_sl = g.net.add_slice(x, (0, 0, 0, 0), (1, half_heads, 1, head_dim), (1, 1, 1, 1))
    rot_sl.set_input(2, half_shape)
    pass_sl = g.net.add_slice(x, (0, half_heads, 0, 0), (1, half_heads, 1, head_dim), (1, 1, 1, 1))
    pass_sl.set_input(2, half_shape)
    rotated = g.net.add_rotary_embedding(
        rot_sl.get_output(0), cos_3d, sin_3d, True, head_dim
    ).get_output(0)
    cat = g.net.add_concatenation([rotated, pass_sl.get_output(0)])
    cat.axis = 1
    return cat.get_output(0)


def build_dit_engine(
    reader: CheckpointReader,
    model_cfg: IrodoriModelConfig,
    *,
    max_latent_frames: int,
    max_ctx_len: int,
    max_cfg_batch: int = 5,
    verbose: bool = False,
    precision: str = "fp32",
    opt_level: int = 1,
) -> bytes:
    """Build ``dit.plan``: 12-layer RF-DiT with LowRankAdaLN, half-RoPE JointAttention, SwiGLU."""
    g = _Graph(verbose=verbose, work=WORK_TYPES[precision])
    dim = model_cfg.model_dim
    num_heads = model_cfg.num_heads
    half_heads = num_heads // 2
    head_dim = model_cfg.head_dim
    eps = model_cfg.norm_eps

    x_t = g.net.add_input("x_t", trt.float32, (-1, -1, model_cfg.latent_dim))
    t_in = g.net.add_input("t", trt.float32, (-1,))
    ctx_k = g.net.add_input(
        "ctx_k", trt.float32, (model_cfg.num_layers, -1, num_heads, -1, head_dim)
    )
    ctx_v = g.net.add_input(
        "ctx_v", trt.float32, (model_cfg.num_layers, -1, num_heads, -1, head_dim)
    )
    attn_mask = g.net.add_input("attn_mask", trt.float32, (-1, 1, 1, -1))

    batch_1d = g.dim_size(x_t, 0)
    seq_1d = g.dim_size(x_t, 1)

    # Dynamic slice shape [B, half_heads, T, head_dim] shared across all blocks' half-RoPE.
    half_h_c = g.const(np.array([half_heads], dtype=np.int64), dtype=np.int64)
    head_d_c = g.const(np.array([head_dim], dtype=np.int64), dtype=np.int64)
    half_shape = g.net.add_concatenation([batch_1d, half_h_c, seq_1d, head_d_c]).get_output(0)

    # Sinusoidal timestep embedding -> cond_module -> (shift_base, scale_base, gate_base).
    half_t = model_cfg.timestep_embed_dim // 2
    freqs = (
        1000.0 * np.exp(-math.log(10000.0) * np.arange(half_t, dtype=np.float64) / half_t)
    ).astype(np.float32)[None, :]
    t_2d = g.net.add_shuffle(t_in)
    t_2d.reshape_dims = (-1, 1)
    angles = g.elem(t_2d.get_output(0), g.const(freqs), trt.ElementWiseOperation.PROD)
    t_cat = g.net.add_concatenation(
        [g.unary(angles, trt.UnaryOperation.COS), g.unary(angles, trt.UnaryOperation.SIN)]
    )
    t_cat.axis = 1
    c = g.silu(g.linear(t_cat.get_output(0), reader.get_f32("cond_module.0.weight")))
    c = g.silu(g.linear(c, reader.get_f32("cond_module.2.weight")))
    c = g.linear(c, reader.get_f32("cond_module.4.weight"))
    c_shuf = g.net.add_shuffle(c)
    c_shuf.reshape_dims = (-1, 1, 3 * dim)
    cond_3d = c_shuf.get_output(0)

    one_i64 = g.const(np.array([1], dtype=np.int64), dtype=np.int64)
    dim_i64 = g.const(np.array([dim], dtype=np.int64), dtype=np.int64)
    cond_chunk_shape = g.net.add_concatenation([batch_1d, one_i64, dim_i64]).get_output(0)

    def _cond_chunk(offset: int) -> trt.ITensor:
        sl = g.net.add_slice(cond_3d, (0, 0, offset), (1, 1, dim), (1, 1, 1))
        sl.set_input(2, cond_chunk_shape)
        return sl.get_output(0)

    shift_base = _cond_chunk(0)
    scale_base = _cond_chunk(dim)
    gate_base = _cond_chunk(2 * dim)

    cos_np, sin_np = _make_rope_tables(max_latent_frames, head_dim, 10000.0)
    cos_3d, sin_3d = g.rope_slice(
        g.const(cos_np), g.const(sin_np), seq_1d, head_dim // 2, batch_1d=batch_1d
    )

    x = g.linear(x_t, reader.get_f32("in_proj.weight"), reader.get_f32("in_proj.bias"))

    for layer_idx in range(model_cfg.num_layers):
        bp = f"blocks.{layer_idx}"
        ap = f"{bp}.attention"

        h, attn_gate = _add_low_rank_adaln(
            g, reader, f"{bp}.attention_adaln", x, shift_base, scale_base, gate_base, eps
        )
        q = g.rmsnorm(
            g.to_heads(g.linear(h, reader.get_f32(f"{ap}.wq.weight")), num_heads, head_dim),
            reader.get_f32(f"{ap}.q_norm.weight"),
            eps,
        )
        k_self = g.rmsnorm(
            g.to_heads(g.linear(h, reader.get_f32(f"{ap}.wk.weight")), num_heads, head_dim),
            reader.get_f32(f"{ap}.k_norm.weight"),
            eps,
        )
        v_self = g.to_heads(g.linear(h, reader.get_f32(f"{ap}.wv.weight")), num_heads, head_dim)

        q = _add_half_rotary(g, q, cos_3d, sin_3d, half_shape, half_heads, head_dim)
        k_self = _add_half_rotary(g, k_self, cos_3d, sin_3d, half_shape, half_heads, head_dim)

        layer_id = g.scalar_i32(layer_idx)
        k_ctx = g.net.add_gather(ctx_k, layer_id, axis=0).get_output(0)
        v_ctx = g.net.add_gather(ctx_v, layer_id, axis=0).get_output(0)

        k_cat = g.net.add_concatenation([k_self, k_ctx])
        k_cat.axis = 2
        v_cat = g.net.add_concatenation([v_self, v_ctx])
        v_cat.axis = 2

        attn_ctx = g.from_heads(
            g.attention(q, k_cat.get_output(0), v_cat.get_output(0), head_dim, mask=attn_mask), dim
        )
        sig_gate = g.act(
            g.linear(h, reader.get_f32(f"{ap}.gate.weight")), trt.ActivationType.SIGMOID
        )
        attn_out = g.linear(
            g.elem(attn_ctx, sig_gate, trt.ElementWiseOperation.PROD),
            reader.get_f32(f"{ap}.wo.weight"),
        )
        x = g.elem(
            x,
            g.elem(attn_gate, attn_out, trt.ElementWiseOperation.PROD),
            trt.ElementWiseOperation.SUM,
        )

        h, mlp_gate = _add_low_rank_adaln(
            g, reader, f"{bp}.mlp_adaln", x, shift_base, scale_base, gate_base, eps
        )
        mlp_out = g.swiglu(
            h,
            reader.get_f32(f"{bp}.mlp.w1.weight"),
            reader.get_f32(f"{bp}.mlp.w2.weight"),
            reader.get_f32(f"{bp}.mlp.w3.weight"),
        )
        x = g.elem(
            x,
            g.elem(mlp_gate, mlp_out, trt.ElementWiseOperation.PROD),
            trt.ElementWiseOperation.SUM,
        )

    x = g.rmsnorm(x, reader.get_f32("out_norm.weight"), eps)
    vel = g.linear(x, reader.get_f32("out_proj.weight"), reader.get_f32("out_proj.bias"))
    vel.name = "velocity"
    g.net.mark_output(vel)

    opt_b = min(2, max_cfg_batch)
    opt_t = min(125, max_latent_frames)
    opt_ctx = min(48, max_ctx_len)
    return g.build(
        {
            "x_t": (
                (1, 1, model_cfg.latent_dim),
                (opt_b, opt_t, model_cfg.latent_dim),
                (max_cfg_batch, max_latent_frames, model_cfg.latent_dim),
            ),
            "t": ((1,), (opt_b,), (max_cfg_batch,)),
            "ctx_k": (
                (model_cfg.num_layers, 1, num_heads, 1, head_dim),
                (model_cfg.num_layers, opt_b, num_heads, opt_ctx, head_dim),
                (model_cfg.num_layers, max_cfg_batch, num_heads, max_ctx_len, head_dim),
            ),
            "ctx_v": (
                (model_cfg.num_layers, 1, num_heads, 1, head_dim),
                (model_cfg.num_layers, opt_b, num_heads, opt_ctx, head_dim),
                (model_cfg.num_layers, max_cfg_batch, num_heads, max_ctx_len, head_dim),
            ),
            "attn_mask": (
                (1, 1, 1, 2),
                (opt_b, 1, 1, opt_t + opt_ctx),
                (max_cfg_batch, 1, 1, max_latent_frames + max_ctx_len),
            ),
        },
        opt_level=opt_level,
        expected_min_outputs={"velocity": (1, 1, model_cfg.latent_dim)},
        expected_max_outputs={"velocity": (max_cfg_batch, max_latent_frames, model_cfg.latent_dim)},
    )


def build_dacvae_decoder_engine(
    codec_cfg: DacvaeCodecConfig,
    weights: dict[str, np.ndarray],
    *,
    max_latent_frames: int,
    verbose: bool = False,
) -> bytes:
    """Build ``dacvae_decoder.plan`` mapping ``(1, 32, T)`` latents to ``(1, 1, T * hop)`` PCM."""
    g = _Graph(verbose=verbose)
    latents = g.net.add_input("latents", trt.float32, (1, codec_cfg.codebook_dim, -1))
    shuf_in = g.net.add_shuffle(latents)
    shuf_in.reshape_dims = (1, codec_cfg.codebook_dim, 1, -1)
    x = shuf_in.get_output(0)

    x = g.conv1d(x, weights["out_proj.weight"], weights["out_proj.bias"], stride=1, padding=0)
    x = g.conv1d(x, weights["model.0.weight"], weights["model.0.bias"], stride=1, padding=3)

    for stage_idx, stride in enumerate(codec_cfg.decoder_rates, start=1):
        x = g.snake1d(x, weights[f"stage.{stage_idx}.snake.alpha"])
        x = g.conv_transpose1d(
            x,
            weights[f"stage.{stage_idx}.up.weight"],
            weights[f"stage.{stage_idx}.up.bias"],
            stride=stride,
            padding=(stride + 1) // 2,
        )
        for ru_idx, dilation in ((4, 1), (5, 3), (8, 9)):
            y = g.snake1d(x, weights[f"stage.{stage_idx}.ru.{ru_idx}.snake0.alpha"])
            y = g.conv1d(
                y,
                weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.weight"],
                weights[f"stage.{stage_idx}.ru.{ru_idx}.conv1.bias"],
                stride=1,
                dilation=dilation,
                padding=3 * dilation,
            )
            y = g.snake1d(y, weights[f"stage.{stage_idx}.ru.{ru_idx}.snake2.alpha"])
            y = g.conv1d(
                y,
                weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.weight"],
                weights[f"stage.{stage_idx}.ru.{ru_idx}.conv3.bias"],
                stride=1,
                padding=0,
            )
            x = g.elem(x, y, trt.ElementWiseOperation.SUM)

    x = g.snake1d(x, weights["head.snake.alpha"])
    x = g.conv1d(x, weights["head.conv.weight"], weights["head.conv.bias"], stride=1, padding=3)
    x = g.act(x, trt.ActivationType.TANH)

    shuf_out = g.net.add_shuffle(x)
    shuf_out.reshape_dims = (1, 1, -1)
    pcm = shuf_out.get_output(0)
    pcm.name = "pcm"
    g.net.mark_output(pcm)

    opt_t = min(125, max_latent_frames)
    return g.build(
        {
            "latents": (
                (1, codec_cfg.codebook_dim, 1),
                (1, codec_cfg.codebook_dim, opt_t),
                (1, codec_cfg.codebook_dim, max_latent_frames),
            )
        },
        opt_level=3,
        expected_min_outputs={"pcm": (1, 1, codec_cfg.hop_length)},
        expected_max_outputs={"pcm": (1, 1, max_latent_frames * codec_cfg.hop_length)},
    )
