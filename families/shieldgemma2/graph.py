# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graphs for ShieldGemma 2 vision and Gemma 3 decoder."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import CheckpointWeights, extract_binary_head_f32, f32_to_bf16_u16
from .config import SUPPORTED_PRECISIONS, ModelConfig, compute_rope_tables

_DTYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}
_WORKSPACE_BYTES = 4 << 30


class _Graph:
    """Minimal strongly typed TensorRT network builder helper."""

    def __init__(self, precision: str, verbose: bool) -> None:
        if precision not in SUPPORTED_PRECISIONS:
            raise ValueError(f"ShieldGemma 2 precision must be one of {sorted(SUPPORTED_PRECISIONS)}")
        self.precision = precision
        self.dtype = _DTYPES[precision]
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.network = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.config = self.builder.create_builder_config()
        self.config.builder_optimization_level = 3
        self.config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, _WORKSPACE_BYTES)
        # Keep FP32 attention and logit head matmuls in full FP32 (not 10-bit TF32) for every build.
        self.config.clear_flag(trt.BuilderFlag.TF32)
        self._storage: list[np.ndarray] = []

    def _trt_weights_f32(self, values: np.ndarray) -> trt.Weights:
        arr = np.ascontiguousarray(values, dtype=np.float32)
        self._storage.append(arr)
        return trt.Weights(arr)

    def _trt_weights_bf16(self, values_u16: np.ndarray) -> trt.Weights:
        arr = np.ascontiguousarray(values_u16, dtype=np.uint16)
        self._storage.append(arr)
        return trt.Weights(trt.DataType.BF16, arr.ctypes.data, arr.size)

    def constant_f32(self, values: np.ndarray) -> trt.ITensor:
        arr = np.ascontiguousarray(values, dtype=np.float32)
        self._storage.append(arr)
        return self.network.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def constant_i32(self, values: np.ndarray) -> trt.ITensor:
        arr = np.ascontiguousarray(values, dtype=np.int32)
        self._storage.append(arr)
        return self.network.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def constant_i64(self, values: np.ndarray) -> trt.ITensor:
        arr = np.ascontiguousarray(values, dtype=np.int64)
        self._storage.append(arr)
        return self.network.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def weight_constant(self, checkpoint: CheckpointWeights, name: str, dtype=None) -> trt.ITensor:
        target = self.dtype if dtype is None else dtype
        if target == trt.float32:
            arr = checkpoint.get_f32(name)
            return self.constant_f32(arr)
        arr_u16 = checkpoint.get_bf16_u16(name)
        return self.network.add_constant(arr_u16.shape, self._trt_weights_bf16(arr_u16)).get_output(0)

    def scalar_f32(self, value: float, rank: int) -> trt.ITensor:
        return self.constant_f32(np.full((1,) * rank, value, dtype=np.float32))

    def cast(self, tensor: trt.ITensor, dtype) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def add(self, lhs: trt.ITensor, rhs: trt.ITensor) -> trt.ITensor:
        return self.network.add_elementwise(lhs, rhs, trt.ElementWiseOperation.SUM).get_output(0)

    def sub(self, lhs: trt.ITensor, rhs: trt.ITensor) -> trt.ITensor:
        return self.network.add_elementwise(lhs, rhs, trt.ElementWiseOperation.SUB).get_output(0)

    def mul(self, lhs: trt.ITensor, rhs: trt.ITensor) -> trt.ITensor:
        return self.network.add_elementwise(lhs, rhs, trt.ElementWiseOperation.PROD).get_output(0)

    def div(self, lhs: trt.ITensor, rhs: trt.ITensor) -> trt.ITensor:
        return self.network.add_elementwise(lhs, rhs, trt.ElementWiseOperation.DIV).get_output(0)

    def reshape(
        self,
        tensor: trt.ITensor,
        shape: tuple[int, ...],
        *,
        first_transpose: tuple[int, ...] | None = None,
        second_transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        if first_transpose is not None:
            layer.first_transpose = first_transpose
        layer.reshape_dims = shape
        if second_transpose is not None:
            layer.second_transpose = second_transpose
        return layer.get_output(0)

    def transpose(self, tensor: trt.ITensor, perm: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.first_transpose = perm
        return layer.get_output(0)

    def matmul(self, lhs: trt.ITensor, rhs: trt.ITensor, *, transpose_rhs: bool = False) -> trt.ITensor:
        op_rhs = trt.MatrixOperation.TRANSPOSE if transpose_rhs else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(lhs, trt.MatrixOperation.NONE, rhs, op_rhs).get_output(0)

    def linear(
        self,
        value: trt.ITensor,
        checkpoint: CheckpointWeights,
        prefix: str,
        *,
        bias: bool = False,
    ) -> trt.ITensor:
        w = self.weight_constant(checkpoint, f"{prefix}.weight")
        out = self.matmul(value, w, transpose_rhs=True)
        if bias:
            b_arr = checkpoint.get_f32(f"{prefix}.bias")
            if self.dtype == trt.bfloat16:
                b_u16 = f32_to_bf16_u16(b_arr)[None, :]
                b = self.network.add_constant(b_u16.shape, self._trt_weights_bf16(b_u16)).get_output(0)
            else:
                b = self.constant_f32(b_arr[None, :])
            out = self.add(out, b)
        return out

    def mean(self, value: trt.ITensor, axis: int) -> trt.ITensor:
        axis %= len(value.shape)
        return self.network.add_reduce(value, trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)

    def layer_norm(
        self, value: trt.ITensor, checkpoint: CheckpointWeights, prefix: str, eps: float
    ) -> trt.ITensor:
        """SigLIP LayerNorm computed in FP32 to avoid low-precision variance drift."""
        rank = len(value.shape)
        x = self.cast(value, trt.float32)
        centered = self.sub(x, self.mean(x, -1))
        var = self.mean(self.mul(centered, centered), -1)
        inv_std = self.network.add_unary(
            self.add(var, self.scalar_f32(eps, rank)), trt.UnaryOperation.SQRT
        ).get_output(0)
        normed = self.div(centered, inv_std)
        w = checkpoint.get_f32(f"{prefix}.weight").reshape((1,) * (rank - 1) + (-1,))
        b = checkpoint.get_f32(f"{prefix}.bias").reshape((1,) * (rank - 1) + (-1,))
        out = self.add(self.mul(normed, self.constant_f32(w)), self.constant_f32(b))
        return self.cast(out, self.dtype)

    def gemma3_rms_norm(
        self, value: trt.ITensor, checkpoint: CheckpointWeights, weight_name: str, eps: float
    ) -> trt.ITensor:
        """Gemma3RMSNorm: FP32 normalization scaled by (1.0 + weight) in FP32, then cast."""
        rank = len(value.shape)
        x = self.cast(value, trt.float32)
        ms = self.mean(self.mul(x, x), -1)
        rms = self.network.add_unary(
            self.add(ms, self.scalar_f32(eps, rank)), trt.UnaryOperation.SQRT
        ).get_output(0)
        normed = self.div(x, rms)
        scale = (1.0 + checkpoint.get_f32(weight_name)).reshape((1,) * (rank - 1) + (-1,))
        out = self.mul(normed, self.constant_f32(scale))
        return self.cast(out, self.dtype)

    def gelu_tanh_f32(self, value: trt.ITensor) -> trt.ITensor:
        """Evaluate gelu_pytorch_tanh in FP32 and return FP32."""
        rank = len(value.shape)
        x = self.cast(value, trt.float32)
        cube = self.mul(self.mul(x, x), x)
        inner = self.mul(
            self.add(x, self.mul(cube, self.scalar_f32(0.044715, rank))),
            self.scalar_f32(math.sqrt(2.0 / math.pi), rank),
        )
        tanh_out = self.network.add_activation(inner, trt.ActivationType.TANH).get_output(0)
        half = self.mul(x, self.scalar_f32(0.5, rank))
        return self.mul(half, self.add(tanh_out, self.scalar_f32(1.0, rank)))

    def sdpa_f32(
        self,
        query: trt.ITensor,
        key: trt.ITensor,
        value: trt.ITensor,
        scale: float,
        *,
        mask: trt.ITensor | None = None,
        softcap: float | None = None,
    ) -> trt.ITensor:
        """Scaled dot-product attention with FP32 score matmul, softmax, and value matmul."""
        q_f32 = self.cast(query, trt.float32)
        k_f32 = self.cast(key, trt.float32)
        v_f32 = self.cast(value, trt.float32)
        scores = self.mul(self.matmul(q_f32, k_f32, transpose_rhs=True), self.scalar_f32(scale, 3))
        if softcap is not None:
            scores = self.div(scores, self.scalar_f32(softcap, 3))
            scores = self.network.add_activation(scores, trt.ActivationType.TANH).get_output(0)
            scores = self.mul(scores, self.scalar_f32(softcap, 3))
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 2
        probs = softmax.get_output(0)
        out_f32 = self.matmul(probs, v_f32, transpose_rhs=False)
        return self.cast(out_f32, self.dtype)

    def finish(self, name: str, profile: trt.IOptimizationProfile | None = None) -> bytes:
        if profile is not None:
            self.config.add_optimization_profile(profile)
        plan = self.builder.build_serialized_network(self.network, self.config)
        if plan is None:
            raise RuntimeError(f"ShieldGemma 2 {name} TensorRT build failed")
        return bytes(plan)


def build_vision_engine(
    config: ModelConfig,
    weights: CheckpointWeights,
    *,
    precision: str,
    verbose: bool = False,
) -> bytes:
    """Build SigLIP vision tower + Gemma3MultiModalProjector: [1,3,H,W] -> [mm_tokens, text_hidden]."""
    v = config.vision
    g = _Graph(precision, verbose)
    n = g.network

    pixels_f32 = n.add_input("pixel_values", trt.float32, (1, v.num_channels, v.image_size, v.image_size))
    pixels = g.cast(pixels_f32, g.dtype)

    vp = "model.vision_tower.vision_model"
    grid, patch = v.grid_size, v.patch_size
    patches = g.reshape(
        g.reshape(pixels, (v.num_channels, grid, patch, grid, patch), second_transpose=(1, 3, 0, 2, 4)),
        (v.num_patches, v.num_channels * patch * patch),
    )
    patch_w = weights.get_f32(f"{vp}.embeddings.patch_embedding.weight").reshape(v.hidden_size, -1)
    patch_b = weights.get_f32(f"{vp}.embeddings.patch_embedding.bias")[None, :]
    if g.dtype == trt.bfloat16:
        pw_c = n.add_constant(patch_w.shape, g._trt_weights_bf16(f32_to_bf16_u16(patch_w))).get_output(0)
        pb_c = n.add_constant(patch_b.shape, g._trt_weights_bf16(f32_to_bf16_u16(patch_b))).get_output(0)
    else:
        pw_c = g.constant_f32(patch_w)
        pb_c = g.constant_f32(patch_b)
    x = g.add(g.matmul(patches, pw_c, transpose_rhs=True), pb_c)
    x = g.add(x, g.weight_constant(weights, f"{vp}.embeddings.position_embedding.weight"))

    heads, head_dim = v.num_attention_heads, v.head_dim
    scale = head_dim**-0.5
    for layer in range(v.num_hidden_layers):
        lp = f"{vp}.encoder.layers.{layer}"
        normed = g.layer_norm(x, weights, f"{lp}.layer_norm1", v.layer_norm_eps)
        q = g.reshape(
            g.linear(normed, weights, f"{lp}.self_attn.q_proj", bias=True),
            (v.num_patches, heads, head_dim),
            second_transpose=(1, 0, 2),
        )
        k = g.reshape(
            g.linear(normed, weights, f"{lp}.self_attn.k_proj", bias=True),
            (v.num_patches, heads, head_dim),
            second_transpose=(1, 0, 2),
        )
        val = g.reshape(
            g.linear(normed, weights, f"{lp}.self_attn.v_proj", bias=True),
            (v.num_patches, heads, head_dim),
            second_transpose=(1, 0, 2),
        )
        attn = g.sdpa_f32(q, k, val, scale)
        merged = g.reshape(attn, (v.num_patches, v.hidden_size), first_transpose=(1, 0, 2))
        x = g.add(x, g.linear(merged, weights, f"{lp}.self_attn.out_proj", bias=True))

        normed = g.layer_norm(x, weights, f"{lp}.layer_norm2", v.layer_norm_eps)
        fc1 = g.linear(normed, weights, f"{lp}.mlp.fc1", bias=True)
        act = g.cast(g.gelu_tanh_f32(fc1), g.dtype)
        x = g.add(x, g.linear(act, weights, f"{lp}.mlp.fc2", bias=True))

    x = g.layer_norm(x, weights, f"{vp}.post_layernorm", v.layer_norm_eps)

    # Gemma3MultiModalProjector: AvgPool2d in FP32 -> Gemma3RMSNorm -> Linear(1152, 2560)
    x_nchw = g.reshape(g.cast(x, trt.float32), (1, v.hidden_size, grid, grid), first_transpose=(1, 0))
    ks = config.projector_kernel_size
    pool = n.add_pooling_nd(x_nchw, trt.PoolingType.AVERAGE, (ks, ks))
    pool.stride_nd = (ks, ks)
    pooled = pool.get_output(0)
    pooled_tokens = g.reshape(
        pooled,
        (v.hidden_size, config.mm_tokens_per_image),
        second_transpose=(1, 0),
    )
    normed_mm = g.gemma3_rms_norm(
        g.cast(pooled_tokens, g.dtype),
        weights,
        "model.multi_modal_projector.mm_soft_emb_norm.weight",
        v.layer_norm_eps,
    )
    proj_w = g.weight_constant(weights, "model.multi_modal_projector.mm_input_projection_weight")
    projected = g.matmul(normed_mm, proj_w, transpose_rhs=False)
    out = g.cast(projected, trt.float32)
    out.name = "image_features"
    n.mark_output(out)
    return g.finish("vision")


def _apply_rope_f32(
    g: _Graph,
    tensor: trt.ITensor,
    heads: int,
    head_dim: int,
    cos: trt.ITensor,
    sin: trt.ITensor,
) -> trt.ITensor:
    """Apply rotate-half RoPE in FP32 on [seq_len, heads, head_dim] and cast back to model dtype."""
    x = g.cast(tensor, trt.float32)
    halves = g.reshape(x, (0, heads, 2, head_dim // 2))
    first = g.network.add_gather(halves, g.constant_i32(np.asarray([0], np.int32)), 2).get_output(0)
    second = g.network.add_gather(halves, g.constant_i32(np.asarray([1], np.int32)), 2).get_output(0)
    neg_second = g.network.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
    cat = g.network.add_concatenation([neg_second, first])
    cat.axis = 2
    rotated = g.reshape(cat.get_output(0), (0, heads, head_dim))
    out = g.add(g.mul(x, cos), g.mul(rotated, sin))
    return g.cast(out, g.dtype)


def _geglu_mlp(
    g: _Graph, hidden: trt.ITensor, weights: CheckpointWeights, layer_prefix: str
) -> trt.ITensor:
    """Gemma 3 GeGLU MLP with FP32 gelu_tanh * up product before down_proj."""
    gate = g.gelu_tanh_f32(g.linear(hidden, weights, f"{layer_prefix}.mlp.gate_proj"))
    up = g.cast(g.linear(hidden, weights, f"{layer_prefix}.mlp.up_proj"), trt.float32)
    # Keep the GeGLU product in FP32 to prevent low-precision overflow/underflow.
    ff = g.cast(g.mul(gate, up), g.dtype)
    return g.linear(ff, weights, f"{layer_prefix}.mlp.down_proj")


def _repeat_kv(g: _Graph, kv: trt.ITensor, kv_heads: int, groups: int, head_dim: int) -> trt.ITensor:
    """Expand [kv_heads, seq_len, head_dim] -> [kv_heads * groups, seq_len, head_dim]."""
    if groups == 1:
        return kv
    # Stack copies along axis 1 then flatten (kv_heads, groups) -> kv_heads * groups.
    expanded = g.reshape(kv, (kv_heads, 1, -1, head_dim))
    cat = g.network.add_concatenation([expanded] * groups)
    cat.axis = 1
    return g.reshape(cat.get_output(0), (kv_heads * groups, -1, head_dim))


def build_decoder_engine(
    config: ModelConfig,
    weights: CheckpointWeights,
    *,
    min_seq_len: int,
    opt_seq_len: int,
    max_seq_len: int,
    precision: str,
    verbose: bool = False,
) -> bytes:
    """Build Gemma3TextModel + 2-class [yes, no] FP32 head for single-pass safety scoring."""
    t = config.text
    if not 1 <= min_seq_len <= opt_seq_len <= max_seq_len <= t.max_position_embeddings:
        raise ValueError(
            f"Invalid decoder sequence bounds ({min_seq_len}, {opt_seq_len}, {max_seq_len}) "
            f"for max_position_embeddings={t.max_position_embeddings}"
        )

    g = _Graph(precision, verbose)
    n = g.network

    embeds_in = n.add_input("inputs_embeds", trt.float32, (-1, t.hidden_size))
    pos_ids = n.add_input("position_ids", trt.int32, (-1,))
    full_mask = n.add_input("full_attention_mask", trt.float32, (1, -1, -1))
    sliding_mask = n.add_input("sliding_attention_mask", trt.float32, (1, -1, -1))

    profile = g.builder.create_optimization_profile()
    profile.set_shape(
        "inputs_embeds",
        (min_seq_len, t.hidden_size),
        (opt_seq_len, t.hidden_size),
        (max_seq_len, t.hidden_size),
    )
    profile.set_shape("position_ids", (min_seq_len,), (opt_seq_len,), (max_seq_len,))
    profile.set_shape(
        "full_attention_mask",
        (1, min_seq_len, min_seq_len),
        (1, opt_seq_len, opt_seq_len),
        (1, max_seq_len, max_seq_len),
    )
    profile.set_shape(
        "sliding_attention_mask",
        (1, min_seq_len, min_seq_len),
        (1, opt_seq_len, opt_seq_len),
        (1, max_seq_len, max_seq_len),
    )

    cos_full_arr, sin_full_arr = compute_rope_tables(
        t.rope_theta, t.head_dim, max_seq_len, linear_factor=t.rope_linear_factor
    )
    cos_slide_arr, sin_slide_arr = compute_rope_tables(
        t.rope_local_base_freq, t.head_dim, max_seq_len, linear_factor=1.0
    )
    rope_cos_full = g.reshape(
        n.add_gather(g.constant_f32(cos_full_arr), pos_ids, 0).get_output(0), (0, 1, t.head_dim)
    )
    rope_sin_full = g.reshape(
        n.add_gather(g.constant_f32(sin_full_arr), pos_ids, 0).get_output(0), (0, 1, t.head_dim)
    )
    rope_cos_slide = g.reshape(
        n.add_gather(g.constant_f32(cos_slide_arr), pos_ids, 0).get_output(0), (0, 1, t.head_dim)
    )
    rope_sin_slide = g.reshape(
        n.add_gather(g.constant_f32(sin_slide_arr), pos_ids, 0).get_output(0), (0, 1, t.head_dim)
    )

    x = g.cast(embeds_in, g.dtype)
    tp = "model.language_model.model"
    heads, kv_heads, head_dim = t.num_attention_heads, t.num_key_value_heads, t.head_dim
    groups = t.num_key_value_groups
    attn_scale = t.query_pre_attn_scalar**-0.5

    for layer_idx in range(t.num_hidden_layers):
        lp = f"{tp}.layers.{layer_idx}"
        layer_type = t.layer_types[layer_idx]
        cos = rope_cos_full if layer_type == "full_attention" else rope_cos_slide
        sin = rope_sin_full if layer_type == "full_attention" else rope_sin_slide
        mask = full_mask if layer_type == "full_attention" else sliding_mask

        residual = x
        h = g.gemma3_rms_norm(x, weights, f"{lp}.input_layernorm.weight", t.rms_norm_eps)
        q = g.reshape(g.linear(h, weights, f"{lp}.self_attn.q_proj"), (0, heads, head_dim))
        k = g.reshape(g.linear(h, weights, f"{lp}.self_attn.k_proj"), (0, kv_heads, head_dim))
        v = g.reshape(
            g.linear(h, weights, f"{lp}.self_attn.v_proj"),
            (0, kv_heads, head_dim),
            second_transpose=(1, 0, 2),
        )
        q = g.gemma3_rms_norm(q, weights, f"{lp}.self_attn.q_norm.weight", t.rms_norm_eps)
        k = g.gemma3_rms_norm(k, weights, f"{lp}.self_attn.k_norm.weight", t.rms_norm_eps)
        q = g.transpose(_apply_rope_f32(g, q, heads, head_dim, cos, sin), (1, 0, 2))
        k = g.transpose(_apply_rope_f32(g, k, kv_heads, head_dim, cos, sin), (1, 0, 2))

        k_rep = _repeat_kv(g, k, kv_heads, groups, head_dim)
        v_rep = _repeat_kv(g, v, kv_heads, groups, head_dim)
        attn = g.sdpa_f32(
            q,
            k_rep,
            v_rep,
            attn_scale,
            mask=mask,
            softcap=t.attn_logit_softcapping,
        )
        merged = g.reshape(attn, (-1, heads * head_dim), first_transpose=(1, 0, 2))
        o_out = g.linear(merged, weights, f"{lp}.self_attn.o_proj")
        o_out = g.gemma3_rms_norm(o_out, weights, f"{lp}.post_attention_layernorm.weight", t.rms_norm_eps)
        x = g.add(residual, o_out)

        residual = x
        h = g.gemma3_rms_norm(x, weights, f"{lp}.pre_feedforward_layernorm.weight", t.rms_norm_eps)
        ff = _geglu_mlp(g, h, weights, lp)
        ff = g.gemma3_rms_norm(ff, weights, f"{lp}.post_feedforward_layernorm.weight", t.rms_norm_eps)
        x = g.add(residual, ff)

    x = g.gemma3_rms_norm(x, weights, f"{tp}.norm.weight", t.rms_norm_eps)

    # Gather last token hidden state [1, hidden_size] and project to [yes, no] logits in FP32.
    shape_tensor = n.add_shape(x).get_output(0)
    seq_len_i64 = n.add_gather(shape_tensor, g.constant_i32(np.asarray([0], np.int32)), 0).get_output(0)
    last_idx = g.sub(seq_len_i64, g.constant_i64(np.asarray([1], np.int64)))
    last_hidden = n.add_gather(x, last_idx, 0).get_output(0)
    last_hidden_f32 = g.cast(last_hidden, trt.float32)

    head_w = extract_binary_head_f32(weights, config)
    logits = g.matmul(last_hidden_f32, g.constant_f32(head_w), transpose_rhs=True)
    if t.final_logit_softcapping is not None:
        cap = g.scalar_f32(t.final_logit_softcapping, 2)
        logits = g.mul(
            n.add_activation(g.div(logits, cap), trt.ActivationType.TANH).get_output(0), cap
        )
    logits_1d = g.reshape(logits, (2,))
    logits_1d.name = "logits"
    n.mark_output(logits_1d)
    return g.finish("decoder", profile=profile)
