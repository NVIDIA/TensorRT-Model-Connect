# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniCPM-OCR text decoder: the Qwen3.5 hybrid stack as a one-token step engine.

Gated DeltaNet ("linear_attention") layers carry a depthwise causal-conv state and an FP32 recurrent state; gated
full-attention layers read a fixed KV cache and return the new key/value row. A prompt position that holds an image
token takes a vision feature row instead of the token embedding (``use_visual_embedding``). The math follows
Transformers' ``modeling_qwen3_5``: zero-centred RMSNorm, gated RMSNorm, ``l2norm`` with eps 1e-6, the delta rule in
FP32, partial rotary embedding with float32 angles, the sigmoid output gate before ``o_proj`` and a tied LM head.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import Checkpoint, ModelConfig
from .graph import Graph
from .native_kernels import add_gdn_forward, gdn_kernels_available

MASKED_SCORE = -1.0e4
DYNAMIC_PREFILL_MAX_TOKENS = 1024
DYNAMIC_PREFILL_OPT_TOKENS = 256


def dynamic_decoder_max_chunk(config: ModelConfig, capacity: int) -> int | None:
    """Return max prefill chunk size when TVM-FFI BYOK dynamic GDN is available."""
    t = config.text
    if (
        not gdn_kernels_available()
        or t.linear_key_dim != t.linear_value_dim
        or t.linear_value_heads % t.linear_key_heads != 0
    ):
        return None
    return min(DYNAMIC_PREFILL_MAX_TOKENS, capacity)


def rope_tables(positions: int, rotary_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """cos/sin [positions, rotary_dim / 2] with the reference's float32 inverse frequencies and angles."""
    exponents = np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim)
    inv_freq = (np.float32(1.0) / np.power(np.float32(theta), exponents)).astype(np.float32)
    angles = np.arange(positions, dtype=np.float32)[:, None] * inv_freq[None, :]
    angles = angles.astype(np.float32)
    return (np.cos(angles.astype(np.float64)).astype(np.float32),
            np.sin(angles.astype(np.float64)).astype(np.float32))


def _native_kv_attention_masks(
    g: Graph,
    token: trt.ITensor,
    cache_write_idx: trt.ITensor,
    kv_len: trt.ITensor,
    capacity: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Build BOOL causal attention [1, 1, 1, T, C] and active-prefix [1, 1, 1, C, 1] masks."""
    net = g.network
    query_len = net.add_shape(token).get_output(0)
    zero_i32 = net.add_constant((), trt.Weights(np.ascontiguousarray(np.array(0, dtype=np.int32)))).get_output(0)
    one_i32 = g.constant(np.array([1], dtype=np.int32), np.int32)
    query_iota = net.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
    query_iota.set_input(0, query_len)
    query_iota.set_input(1, zero_i32)
    query_iota.set_input(2, one_i32)
    query_positions = g.add(query_iota.get_output(0), cache_write_idx)
    query_limits = g.add(query_positions, one_i32)
    one_i64 = g.constant(np.array([1], dtype=np.int64), np.int64)
    qlim_shape = g.concat([query_len, one_i64], 0)
    qlim_2d = net.add_shuffle(query_limits)
    qlim_2d.set_input(1, qlim_shape)

    key_positions = g.constant(np.arange(capacity, dtype=np.int32).reshape(1, capacity), np.int32)
    active_len = g.reshape(kv_len, (1, 1))
    causal = g.binary(key_positions, qlim_2d.get_output(0), trt.ElementWiseOperation.LESS)
    active = g.binary(key_positions, active_len, trt.ElementWiseOperation.LESS)
    valid = g.binary(causal, active, trt.ElementWiseOperation.AND)

    valid_shape = net.add_shape(valid).get_output(0)
    leading_ones = g.constant(np.array([1, 1, 1], dtype=np.int64), np.int64)
    mask_shape = g.concat([leading_ones, valid_shape], 0)
    attn_mask = net.add_shuffle(valid)
    attn_mask.set_input(1, mask_shape)
    active_prefix = g.reshape(active, (1, 1, 1, capacity, 1))
    return attn_mask.get_output(0), active_prefix


class _Builder:
    """Holds the graph, the checkpoint and the text geometry while one engine is built."""

    def __init__(self, g: Graph, checkpoint: Checkpoint, config: ModelConfig, capacity: int) -> None:
        self.g = g
        self.ck = checkpoint
        self.t = config.text
        self.capacity = capacity
        t = self.t
        self.key_dim = t.linear_key_heads * t.linear_key_dim
        self.value_dim = t.linear_value_heads * t.linear_value_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.kv_dim = t.num_kv_heads * t.head_dim

    def weight(self, name: str, shape) -> np.ndarray:
        return self.ck.tensor(name, shape)

    def projection(self, name: str, out_width: int, in_width: int) -> np.ndarray:
        return np.ascontiguousarray(self.weight(name, (out_width, in_width)).T)

    def project(self, x, name: str, out_width: int, in_width: int):
        """The linear layer of checkpoint module ``name`` (FP8 when the build quantizes it)."""
        return self.g.linear(x, self.projection(f"{name}.weight", out_width, in_width), name=name)

    def centred_norm(self, x, name: str, width: int):
        # Qwen3_5RMSNorm: norm in FP32, scale by (1 + w), cast back.
        return self.g.rms_norm(x, 1.0 + self.weight(name, (width,)), self.t.rms_norm_eps)

    def mlp(self, x, prefix: str):
        t, g = self.t, self.g
        gate = self.project(x, f"{prefix}.mlp.gate_proj", t.intermediate_size, t.hidden_size)
        up = self.project(x, f"{prefix}.mlp.up_proj", t.intermediate_size, t.hidden_size)
        hidden = g.mul(g.silu(gate), up)
        return self.project(hidden, f"{prefix}.mlp.down_proj", t.hidden_size, t.intermediate_size)

    def softplus(self, x):
        """F.softplus (beta 1, threshold 20) in FP32 with an accurate log1p."""
        g = self.g
        clipped = g.binary(x, g.scalar(20.0, trt.float32, 2), trt.ElementWiseOperation.MIN)
        e = g.unary(clipped, trt.UnaryOperation.EXP)
        u = g.add(e, g.scalar(1.0, trt.float32, 2))
        d = g.sub(u, g.scalar(1.0, trt.float32, 2))
        # log1p(e) = log(u) * e / (u - 1); exact e when 1 + e rounds to 1.
        safe_d = g.binary(d, g.scalar(1e-30, trt.float32, 2), trt.ElementWiseOperation.MAX)
        log1p = g.div(g.mul(g.unary(u, trt.UnaryOperation.LOG), e), safe_d)
        tiny = g.binary(d, g.scalar(0.0, trt.float32, 2), trt.ElementWiseOperation.EQUAL)
        log1p = g.network.add_select(tiny, e, log1p).get_output(0)
        above = g.binary(x, g.scalar(20.0, trt.float32, 2), trt.ElementWiseOperation.GREATER)
        return g.network.add_select(above, x, log1p).get_output(0)

    def delta_net(self, x, conv_state, ssm_state, prefix: str):
        g, t = self.g, self.t
        p = f"{prefix}.linear_attn"
        heads, key_dim, value_dim = t.linear_value_heads, t.linear_key_dim, t.linear_value_dim
        qkv = self.project(x, f"{p}.in_proj_qkv", self.conv_dim, t.hidden_size)
        z = self.project(x, f"{p}.in_proj_z", self.value_dim, t.hidden_size)
        b = self.project(x, f"{p}.in_proj_b", heads, t.hidden_size)
        a = self.project(x, f"{p}.in_proj_a", heads, t.hidden_size)

        # Depthwise causal conv over [previous kernel - 1 inputs, current input], then SiLU.
        kernel = t.linear_conv_kernel
        window = g.concat([g.slice(g.to_work(conv_state), (0, 1), (self.conv_dim, kernel - 1)),
                           g.reshape(qkv, (self.conv_dim, 1))], axis=1)
        present_conv = g.fp32(window)
        conv_w = g.constant(g.rounded(self.weight(f"{p}.conv1d.weight", (self.conv_dim, 1, kernel))
                                      .reshape(self.conv_dim, kernel)))
        # Products of build-precision values are exact in FP32; accumulate in FP32.
        conv = g.reduce(g.mul(present_conv, conv_w), trt.ReduceOperation.SUM, 1)
        if self.ck.has(f"{p}.conv1d.bias"):
            conv = g.add(conv, g.constant(g.rounded(self.weight(f"{p}.conv1d.bias", (self.conv_dim,)))
                                          .reshape(self.conv_dim, 1)))
        mixed = g.silu(g.to_work(conv))
        mixed = g.reshape(mixed, (1, self.conv_dim))
        q = g.reshape(g.slice(mixed, (0, 0), (1, self.key_dim)), (heads, key_dim))
        k = g.reshape(g.slice(mixed, (0, self.key_dim), (1, self.key_dim)), (heads, key_dim))
        v = g.reshape(g.slice(mixed, (0, 2 * self.key_dim), (1, self.value_dim)), (heads, value_dim))

        def l2norm(tensor):
            tensor = g.fp32(tensor)
            total = g.reduce(g.mul(tensor, tensor), trt.ReduceOperation.SUM, 1)
            inv = g.unary(g.unary(g.add(total, g.scalar(1e-6, trt.float32, 2)), trt.UnaryOperation.SQRT),
                          trt.UnaryOperation.RECIP)
            return g.mul(tensor, inv)

        q = g.mul(l2norm(q), g.scalar(key_dim ** -0.5, trt.float32, 2))
        k = l2norm(k)
        v = g.fp32(v)
        beta = g.reshape(g.fp32(g.activation(b, trt.ActivationType.SIGMOID)), (heads, 1))
        a_log = self.weight(f"{p}.A_log", (heads,))
        decay_rate = g.constant(-np.exp(g.rounded(a_log)).reshape(1, heads))
        dt_bias = g.constant(g.rounded(self.weight(f"{p}.dt_bias", (heads,))).reshape(1, heads))
        log_decay = g.mul(decay_rate, self.softplus(g.add(g.fp32(a), dt_bias)))
        decay = g.reshape(g.unary(log_decay, trt.UnaryOperation.EXP), (heads, 1, 1))

        # Delta rule on S [heads, key, value], all in FP32 with elementwise products and sums.
        state = g.mul(ssm_state, decay)
        k_col = g.reshape(k, (heads, key_dim, 1))
        memory = g.reshape(g.reduce(g.mul(state, k_col), trt.ReduceOperation.SUM, 1), (heads, value_dim))
        delta = g.mul(g.sub(v, memory), beta)
        state = g.add(state, g.mul(k_col, g.reshape(delta, (heads, 1, value_dim))))
        q_col = g.reshape(q, (heads, key_dim, 1))
        core = g.reshape(g.reduce(g.mul(state, q_col), trt.ReduceOperation.SUM, 1), (heads, value_dim))

        # Qwen3_5RMSNormGated: norm in FP32, cast, scale in the build precision, gate with FP32 SiLU.
        core = g.to_work(core)
        norm_w = g.rounded(self.weight(f"{p}.norm.weight", (value_dim,)))
        normed = g.rms_norm(core, np.ones(value_dim, dtype=np.float32), t.rms_norm_eps)
        normed = g.mul(normed, g.constant(norm_w.reshape(1, value_dim), g.np_work))
        gate = g.silu32(g.reshape(z, (heads, value_dim)))
        gated = g.to_work(g.mul(g.fp32(normed), gate))
        out = self.project(g.reshape(gated, (1, self.value_dim)), f"{p}.out_proj", t.hidden_size, self.value_dim)
        return out, present_conv, state

    def delta_net_dynamic(self, x, conv_state, ssm_state, prefix: str, max_chunk: int):
        g, t = self.g, self.t
        p = f"{prefix}.linear_attn"
        heads, key_heads, head_dim = t.linear_value_heads, t.linear_key_heads, t.linear_value_dim
        qkv = self.project(x, f"{p}.in_proj_qkv", self.conv_dim, t.hidden_size)
        z = self.project(x, f"{p}.in_proj_z", self.value_dim, t.hidden_size)
        b = self.project(x, f"{p}.in_proj_b", heads, t.hidden_size)
        a = self.project(x, f"{p}.in_proj_a", heads, t.hidden_size)

        kernel = t.linear_conv_kernel
        conv_w = g.constant(
            self.weight(f"{p}.conv1d.weight", (self.conv_dim, 1, kernel)).reshape(self.conv_dim, kernel),
            g.np_work,
        )
        if self.ck.has(f"{p}.conv1d.bias"):
            conv_bias_arr = self.weight(f"{p}.conv1d.bias", (self.conv_dim,))
        else:
            conv_bias_arr = np.zeros((self.conv_dim,), dtype=np.float32)
        conv_bias = g.constant(conv_bias_arr, g.np_work)
        a_log = self.weight(f"{p}.A_log", (heads,))
        a_const = g.constant(-np.exp(g.rounded(a_log)).astype(np.float32), np.float32)
        dt_bias = g.constant(g.rounded(self.weight(f"{p}.dt_bias", (heads,))).astype(np.float32), np.float32)
        norm_w = g.constant(g.rounded(self.weight(f"{p}.norm.weight", (head_dim,))).astype(np.float32), np.float32)

        gated, present_conv, present_ssm = add_gdn_forward(
            g.network,
            qkv=qkv,
            z=z,
            a_raw=a,
            b_raw=b,
            conv_state_in=conv_state,
            conv_w=conv_w,
            conv_bias=conv_bias,
            A=a_const,
            dt_bias=dt_bias,
            norm_w=norm_w,
            ssm_state_in=ssm_state,
            num_heads=heads,
            num_kv_heads=key_heads,
            head_dim=head_dim,
            max_tokens=max_chunk,
            eps=t.rms_norm_eps,
        )
        out = self.project(gated, f"{p}.out_proj", t.hidden_size, self.value_dim)
        return out, present_conv, present_ssm

    def attention(self, x, cache_k, cache_v, mask, position, cos, sin, prefix: str):
        g, t = self.g, self.t
        p = f"{prefix}.self_attn"
        heads, kv_heads, head_dim = t.num_heads, t.num_kv_heads, t.head_dim
        q_proj = self.projection(f"{p}.q_proj.weight", 2 * heads * head_dim, t.hidden_size)
        # The q projection interleaves per head: [query (head_dim), gate (head_dim)].
        columns = np.arange(2 * heads * head_dim).reshape(heads, 2 * head_dim)
        # Both halves read the same input, so they share the input scale of q_proj.
        query = g.linear(x, np.ascontiguousarray(q_proj[:, columns[:, :head_dim].reshape(-1)]),
                         name=f"{p}.q_proj")
        gate = g.linear(x, np.ascontiguousarray(q_proj[:, columns[:, head_dim:].reshape(-1)]),
                        name=f"{p}.q_proj")
        key = self.project(x, f"{p}.k_proj", self.kv_dim, t.hidden_size)
        value = self.project(x, f"{p}.v_proj", self.kv_dim, t.hidden_size)

        def norm_heads(tensor, count, name):
            rows = g.reshape(tensor, (1, count, head_dim))
            normed = g.rms_norm(rows, 1.0 + self.weight(f"{p}.{name}.weight", (head_dim,)), t.rms_norm_eps)
            return normed  # [1, count, head_dim]

        def rotate(tensor, count):
            # [1, count, head_dim] -> [1, count, 1, head_dim] for the rotary layer, positions [1, 1].
            rows = g.reshape(tensor, (1, count, 1, head_dim))
            layer = g.network.add_rotary_embedding(rows, cos, sin, False, t.rotary_dim)
            layer.set_input(3, g.reshape(position, (1, 1)))
            return layer.get_output(0)

        q = rotate(norm_heads(query, heads, "q_norm"), heads)  # [1, heads, 1, dim]
        k = rotate(norm_heads(key, kv_heads, "k_norm"), kv_heads)  # [1, kv_heads, 1, dim]
        k_row = g.reshape(k, (1, self.kv_dim))
        v_row = g.reshape(value, (1, self.kv_dim))
        keys = g.concat([cache_k, k_row], axis=0)
        values = g.concat([cache_v, v_row], axis=0)
        window = self.capacity + 1

        def heads_first(rows):
            return g.transpose(g.reshape(rows, (window, kv_heads, head_dim)), (1, 0, 2))

        context = g.grouped_query_attention(g.reshape(q, (heads, head_dim)), heads_first(keys), heads_first(values),
                                            g.reshape(mask, (window,)), scale=head_dim ** -0.5)
        gated = g.mul(context, g.activation(gate, trt.ActivationType.SIGMOID))
        out = self.project(gated, f"{p}.o_proj", t.hidden_size, heads * head_dim)
        return out, k_row, v_row

    def attention_dynamic(
        self, x, cache_k, cache_v, cache_write_idx, attn_mask, active_prefix, position, cos, sin, prefix: str
    ):
        g, t = self.g, self.t
        p = f"{prefix}.self_attn"
        heads, kv_heads, head_dim = t.num_heads, t.num_kv_heads, t.head_dim
        q_proj = self.projection(f"{p}.q_proj.weight", 2 * heads * head_dim, t.hidden_size)
        columns = np.arange(2 * heads * head_dim).reshape(heads, 2 * head_dim)
        # Both halves read the same input, so they share the input scale of q_proj.
        query = g.linear(x, np.ascontiguousarray(q_proj[:, columns[:, :head_dim].reshape(-1)]),
                         name=f"{p}.q_proj")
        gate = g.linear(x, np.ascontiguousarray(q_proj[:, columns[:, head_dim:].reshape(-1)]),
                        name=f"{p}.q_proj")
        key = self.project(x, f"{p}.k_proj", self.kv_dim, t.hidden_size)
        value = self.project(x, f"{p}.v_proj", self.kv_dim, t.hidden_size)

        pos_2d = g.reshape(position, (1, -1))

        def norm_and_rotate(tensor, count, name):
            rows = g.reshape(tensor, (-1, count, head_dim))
            normed = g.rms_norm(
                rows, 1.0 + self.weight(f"{p}.{name}.weight", (head_dim,)), t.rms_norm_eps
            )
            heads_4d = g.transpose(g.reshape(normed, (1, -1, count, head_dim)), (0, 2, 1, 3))
            layer = g.network.add_rotary_embedding(heads_4d, cos, sin, False, t.rotary_dim)
            layer.set_input(3, pos_2d)
            return layer.get_output(0)

        q_4d = norm_and_rotate(query, heads, "q_norm")
        k_4d = norm_and_rotate(key, kv_heads, "k_norm")
        v_4d = g.transpose(g.reshape(value, (1, -1, kv_heads, head_dim)), (0, 2, 1, 3))

        update_k = g.network.add_kv_cache_update(
            cache_k, k_4d, cache_write_idx, trt.KVCacheMode.LINEAR
        )
        update_v = g.network.add_kv_cache_update(
            cache_v, v_4d, cache_write_idx, trt.KVCacheMode.LINEAR
        )
        if update_k is None or update_v is None:
            raise RuntimeError("minicpm_ocr: TensorRT failed to create KV cache update layers")
        cache_k_out = update_k.get_output(0)
        cache_v_out = update_v.get_output(0)
        groups = heads // kv_heads
        q_grouped = g.reshape(q_4d, (1, kv_heads, groups, -1, head_dim))
        k_grouped = g.reshape(cache_k_out, (1, kv_heads, 1, self.capacity, head_dim))
        v_grouped = g.reshape(cache_v_out, (1, kv_heads, 1, self.capacity, head_dim))
        zero = g.scalar(0.0, g.work, 5)
        safe_k = g.network.add_select(active_prefix, k_grouped, zero).get_output(0)
        safe_v = g.network.add_select(active_prefix, v_grouped, zero).get_output(0)

        q_scaled = g.mul(g.fp32(q_grouped), g.scalar(head_dim ** -0.5, trt.float32, 5))
        scores = g.network.add_matrix_multiply(
            q_scaled,
            trt.MatrixOperation.NONE,
            g.fp32(safe_k),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        blocked = g.scalar(-1.0e30, trt.float32, 5)
        masked_scores = g.network.add_select(attn_mask, scores, blocked).get_output(0)
        softmax = g.network.add_softmax(masked_scores)
        if softmax is None:
            raise RuntimeError("minicpm_ocr: TensorRT rejected the native KV attention softmax layer")
        softmax.axes = 1 << 4
        probs = g.fp32(g.to_work(softmax.get_output(0)))
        ctx_grouped = g.network.add_matrix_multiply(
            probs,
            trt.MatrixOperation.NONE,
            g.fp32(safe_v),
            trt.MatrixOperation.NONE,
        ).get_output(0)
        ctx_4d = g.to_work(g.reshape(ctx_grouped, (1, heads, -1, head_dim)))
        ctx = g.transpose(ctx_4d, (0, 2, 1, 3))
        ctx = g.reshape(ctx, (-1, heads * head_dim))
        gated = g.mul(ctx, g.activation(gate, trt.ActivationType.SIGMOID))
        out = self.project(gated, f"{p}.o_proj", t.hidden_size, heads * head_dim)
        return out, cache_k_out, cache_v_out


def _build_dynamic_decoder_engine(
    checkpoint: Checkpoint,
    config: ModelConfig,
    precision: str,
    capacity: int,
    max_chunk: int,
    verbose: bool,
    quant=None,
) -> bytes:
    t = config.text
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_config = builder.create_builder_config()
    build_config.builder_optimization_level = 3
    if precision == "fp32":
        build_config.clear_flag(trt.BuilderFlag.TF32)
    else:
        build_config.set_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names and kernels in the plan, so that the FP8 GEMMs can be checked.
        build_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    g = Graph(network, trt.float16 if precision == "fp16" else trt.float32, quant)
    b = _Builder(g, checkpoint, config, capacity)

    token = network.add_input("token_id", trt.int32, (-1,))
    position = network.add_input("position_id", trt.int32, (-1,))
    visual = network.add_input("visual_embedding", g.work, (-1, t.hidden_size))
    use_visual = network.add_input("use_visual_embedding", trt.int32, (-1, 1))
    cache_write_idx = network.add_input("cache_write_idx", trt.int32, (1,))
    kv_len = network.add_input("kv_len", trt.int32, (1,))

    linear_layers = [i for i, kind in enumerate(t.layer_types) if kind == "linear_attention"]
    attention_layers = [i for i, kind in enumerate(t.layer_types) if kind == "full_attention"]
    conv_shape = (b.conv_dim, t.linear_conv_kernel)
    ssm_shape = (t.linear_value_heads, t.linear_key_dim, t.linear_value_dim)
    kv_shape = (1, t.num_kv_heads, capacity, t.head_dim)
    conv_inputs = [network.add_input(f"conv_state_{i}", g.work, conv_shape) for i in range(len(linear_layers))]
    ssm_inputs = [network.add_input(f"ssm_state_{i}", trt.float32, ssm_shape) for i in range(len(linear_layers))]
    cache_k = [network.add_input(f"cache_k_{i}", g.work, kv_shape) for i in range(len(attention_layers))]
    cache_v = [network.add_input(f"cache_v_{i}", g.work, kv_shape) for i in range(len(attention_layers))]

    opt_chunk = min(DYNAMIC_PREFILL_OPT_TOKENS, max_chunk)
    prefill_profile = builder.create_optimization_profile()
    prefill_profile.set_shape("token_id", (1,), (opt_chunk,), (max_chunk,))
    prefill_profile.set_shape("position_id", (1,), (opt_chunk,), (max_chunk,))
    prefill_profile.set_shape("visual_embedding", (1, t.hidden_size), (opt_chunk, t.hidden_size),
                              (max_chunk, t.hidden_size))
    prefill_profile.set_shape("use_visual_embedding", (1, 1), (opt_chunk, 1), (max_chunk, 1))
    build_config.add_optimization_profile(prefill_profile)

    decode_profile = builder.create_optimization_profile()
    decode_profile.set_shape("token_id", (1,), (1,), (1,))
    decode_profile.set_shape("position_id", (1,), (1,), (1,))
    decode_profile.set_shape("visual_embedding", (1, t.hidden_size), (1, t.hidden_size), (1, t.hidden_size))
    decode_profile.set_shape("use_visual_embedding", (1, 1), (1, 1), (1, 1))
    build_config.add_optimization_profile(decode_profile)

    embedding = checkpoint.tensor("model.language_model.embed_tokens.weight", (t.vocab_size, t.hidden_size))
    table = g.constant(embedding, g.np_work)
    x = network.add_gather(table, token, 0).get_output(0)
    x = network.add_select(g.cast(use_visual, trt.bool), visual, g.reshape(x, (-1, t.hidden_size))).get_output(0)

    cos, sin = rope_tables(capacity + 1, t.rotary_dim, t.rope_theta)
    cos_t, sin_t = g.constant(cos, g.np_work), g.constant(sin, g.np_work)
    attn_mask, active_prefix = _native_kv_attention_masks(g, token, cache_write_idx, kv_len, capacity)
    presents = []
    linear_index = attention_index = 0
    for layer, kind in enumerate(t.layer_types):
        prefix = f"model.language_model.layers.{layer}"
        normed = b.centred_norm(x, f"{prefix}.input_layernorm.weight", t.hidden_size)
        if kind == "linear_attention":
            out, present_conv, present_ssm = b.delta_net_dynamic(
                normed, conv_inputs[linear_index], ssm_inputs[linear_index], prefix, max_chunk
            )
            presents += [
                (f"present_conv_{linear_index}", present_conv, g.work),
                (f"present_ssm_{linear_index}", present_ssm, trt.float32),
            ]
            linear_index += 1
        else:
            out, ck_out, cv_out = b.attention_dynamic(
                normed,
                cache_k[attention_index],
                cache_v[attention_index],
                cache_write_idx,
                attn_mask,
                active_prefix,
                position,
                cos_t,
                sin_t,
                prefix,
            )
            presents += [
                (f"cache_k_out_{attention_index}", ck_out, g.work),
                (f"cache_v_out_{attention_index}", cv_out, g.work),
            ]
            attention_index += 1
        x = g.add(x, out)
        x = g.add(x, b.mlp(b.centred_norm(x, f"{prefix}.post_attention_layernorm.weight", t.hidden_size), prefix))

    seq_shape = network.add_shape(token).get_output(0)
    last_idx = g.sub(seq_shape, g.constant(np.array([1], dtype=np.int64), np.int64))
    x_last = network.add_gather(x, last_idx, 0).get_output(0)
    x_last = b.centred_norm(x_last, "model.language_model.norm.weight", t.hidden_size)
    logits = g.linear(x_last, np.ascontiguousarray(embedding.T))
    logits = g.fp32(logits)
    logits.name = "logits"
    network.mark_output(logits)
    for name, tensor, dtype in presents:
        tensor = g.cast(tensor, dtype)
        tensor.name = name
        network.mark_output(tensor)

    plan = builder.build_serialized_network(network, build_config)
    if plan is None:
        raise RuntimeError("minicpm_ocr: TensorRT failed to build the dynamic dual-profile decoder engine")
    return bytes(plan)


_UNSET = object()


def build_decoder_engine(
    checkpoint: Checkpoint,
    config: ModelConfig,
    precision: str,
    capacity: int,
    verbose: bool,
    *,
    max_chunk: int | None | object = _UNSET,
    quant=None,
) -> bytes:
    resolved_max_chunk = (
        dynamic_decoder_max_chunk(config, capacity) if max_chunk is _UNSET else max_chunk
    )
    if resolved_max_chunk is not None:
        return _build_dynamic_decoder_engine(
            checkpoint, config, precision, capacity, int(resolved_max_chunk), verbose, quant
        )
    t = config.text
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_config = builder.create_builder_config()
    build_config.builder_optimization_level = 3
    if precision == "fp32":
        build_config.clear_flag(trt.BuilderFlag.TF32)
    else:
        # FP32 matrix products only ever multiply FP16 values cast to FP32 (exact in TF32); the recurrence uses
        # elementwise products and sums, which TF32 does not touch.
        build_config.set_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names and kernels in the plan, so that the FP8 GEMMs can be checked.
        build_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    g = Graph(network, trt.float16 if precision == "fp16" else trt.float32, quant)
    b = _Builder(g, checkpoint, config, capacity)

    token = network.add_input("token_id", trt.int32, (1,))
    position = network.add_input("position_id", trt.int32, (1,))
    mask = network.add_input("attention_mask", trt.float32, (1, capacity + 1))
    visual = network.add_input("visual_embedding", g.work, (1, t.hidden_size))
    use_visual = network.add_input("use_visual_embedding", trt.int32, (1, 1))
    linear_layers = [i for i, kind in enumerate(t.layer_types) if kind == "linear_attention"]
    attention_layers = [i for i, kind in enumerate(t.layer_types) if kind == "full_attention"]
    conv_shape = (b.conv_dim, t.linear_conv_kernel)
    ssm_shape = (t.linear_value_heads, t.linear_key_dim, t.linear_value_dim)
    conv_inputs = [network.add_input(f"conv_state_{i}", trt.float32, conv_shape) for i in range(len(linear_layers))]
    ssm_inputs = [network.add_input(f"ssm_state_{i}", trt.float32, ssm_shape) for i in range(len(linear_layers))]
    cache_k = [network.add_input(f"cache_k_{i}", g.work, (capacity, b.kv_dim)) for i in range(len(attention_layers))]
    cache_v = [network.add_input(f"cache_v_{i}", g.work, (capacity, b.kv_dim)) for i in range(len(attention_layers))]

    embedding = checkpoint.tensor("model.language_model.embed_tokens.weight", (t.vocab_size, t.hidden_size))
    table = g.constant(embedding, g.np_work)
    x = network.add_gather(table, token, 0).get_output(0)
    x = network.add_select(g.cast(use_visual, trt.bool), visual, g.reshape(x, (1, t.hidden_size))).get_output(0)

    cos, sin = rope_tables(capacity + 1, t.rotary_dim, t.rope_theta)
    cos_t, sin_t = g.constant(cos, g.np_work), g.constant(sin, g.np_work)
    attention_mask = mask  # FP32 additive scores, applied in FP32
    presents = []
    linear_index = attention_index = 0
    for layer, kind in enumerate(t.layer_types):
        prefix = f"model.language_model.layers.{layer}"
        normed = b.centred_norm(x, f"{prefix}.input_layernorm.weight", t.hidden_size)
        if kind == "linear_attention":
            out, present_conv, present_ssm = b.delta_net(normed, conv_inputs[linear_index], ssm_inputs[linear_index],
                                                         prefix)
            presents += [(f"present_conv_{linear_index}", present_conv, trt.float32),
                         (f"present_ssm_{linear_index}", present_ssm, trt.float32)]
            linear_index += 1
        else:
            out, k_row, v_row = b.attention(normed, cache_k[attention_index], cache_v[attention_index],
                                            attention_mask, position, cos_t, sin_t, prefix)
            presents += [(f"present_k_{attention_index}", k_row, g.work),
                         (f"present_v_{attention_index}", v_row, g.work)]
            attention_index += 1
        x = g.add(x, out)
        x = g.add(x, b.mlp(b.centred_norm(x, f"{prefix}.post_attention_layernorm.weight", t.hidden_size), prefix))

    x = b.centred_norm(x, "model.language_model.norm.weight", t.hidden_size)
    logits = g.linear(x, np.ascontiguousarray(embedding.T))
    logits = g.fp32(logits)
    logits.name = "logits"
    network.mark_output(logits)
    for name, tensor, dtype in presents:
        tensor = g.cast(tensor, dtype)
        tensor.name = name
        network.mark_output(tensor)

    plan = builder.build_serialized_network(network, build_config)
    if plan is None:
        raise RuntimeError("minicpm_ocr: TensorRT failed to build the decoder engine")
    return bytes(plan)
