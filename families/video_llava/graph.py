# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed CLIP vision/video towers, multimodal projector, and Llama decoder."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16, LM_HEAD, PROJECTOR, TEXT
from .config import ModelConfig

_NONE = trt.MatrixOperation.NONE
_TRANSPOSE = trt.MatrixOperation.TRANSPOSE
_EW = trt.ElementWiseOperation


class _Graph:
    """Strongly typed TRT network owning host constant arrays for the build."""

    def __init__(self, verbose: bool) -> None:
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.network = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        self.config = self.builder.create_builder_config()
        self.config.builder_optimization_level = 1
        self.config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        self.config.clear_flag(trt.BuilderFlag.TF32)
        self.profile = self.builder.create_optimization_profile()
        self.constants: list[np.ndarray] = []

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        return (
            tensor if tensor.dtype == dtype else self.network.add_cast(tensor, dtype).get_output(0)
        )

    def constant(
        self,
        value: np.ndarray,
        dtype: trt.DataType | None = None,
        shape: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        array = np.ascontiguousarray(value)
        if dtype is trt.bfloat16:
            array = np.ascontiguousarray(array, dtype=BF16)
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        elif dtype is None and array.dtype == BF16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            if dtype is not None:
                np_dtype = {
                    trt.float32: np.float32,
                    trt.float16: np.float16,
                    trt.int32: np.int32,
                    trt.int64: np.int64,
                }[dtype]
                array = np.ascontiguousarray(array, dtype=np_dtype)
            weights = trt.Weights(array)
        self.constants.append(array)
        return self.network.add_constant(
            tuple(array.shape) if shape is None else shape, weights
        ).get_output(0)

    def scalar(self, value: float, rank: int, dtype: trt.DataType = trt.float32) -> trt.ITensor:
        tensor = self.constant(np.full((1,) * rank, value, dtype=np.float32), trt.float32)
        return self.cast(tensor, dtype)

    def shuffle(
        self,
        value: trt.ITensor,
        shape: tuple[int, ...] | None = None,
        permutation: tuple[int, ...] | None = None,
        first: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self.network.add_shuffle(value)
        if first is not None:
            layer.first_transpose = first
        if shape is not None:
            layer.reshape_dims = shape
        if permutation is not None:
            layer.second_transpose = permutation
        return layer.get_output(0)

    def ew(
        self, left: trt.ITensor, right: trt.ITensor, op: trt.ElementWiseOperation
    ) -> trt.ITensor:
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.ew(left, right, _EW.SUM)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.ew(left, right, _EW.PROD)

    def unary(self, value: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.network.add_unary(value, op).get_output(0)

    def linear_fp32(
        self, value: trt.ITensor, weight: np.ndarray, bias: np.ndarray | None = None
    ) -> trt.ITensor:
        """``value @ weight.T (+ bias)`` in FP32 with BF16 stored constants."""
        rank = len(value.shape)
        w = self.cast(
            self.constant(weight, trt.bfloat16, (1,) * (rank - 2) + tuple(weight.shape)),
            trt.float32,
        )
        result = self.network.add_matrix_multiply(
            self.cast(value, trt.float32), _NONE, w, _TRANSPOSE
        ).get_output(0)
        if bias is not None:
            b = self.cast(
                self.constant(bias, trt.bfloat16, (1,) * (rank - 1) + (bias.size,)), trt.float32
            )
            result = self.add(result, b)
        return result

    def linear_fp16(
        self, value: trt.ITensor, weight: np.ndarray, bias: np.ndarray | None = None
    ) -> trt.ITensor:
        """``value @ weight.T (+ bias)`` as an FP16 GEMM with an FP32 result and FP32 bias."""
        rank = len(value.shape)
        half = np.asarray(weight, np.float32).astype(np.float16)
        if not np.isfinite(half).all():
            raise ValueError("Video-LLaVA vision weight does not fit FP16")
        w = self.constant(half, trt.float16, (1,) * (rank - 2) + tuple(weight.shape))
        result = self.network.add_matrix_multiply(
            self.cast(value, trt.float16), _NONE, w, _TRANSPOSE
        ).get_output(0)
        result = self.cast(result, trt.float32)
        if bias is not None:
            b = self.cast(
                self.constant(bias, trt.bfloat16, (1,) * (rank - 1) + (bias.size,)), trt.float32
            )
            result = self.add(result, b)
        return result

    def linear_bf16(self, value: trt.ITensor, weight: np.ndarray) -> trt.ITensor:
        """``value @ weight.T`` in BF16 for large Llama projections."""
        rank = len(value.shape)
        w = self.constant(weight, trt.bfloat16, (1,) * (rank - 2) + tuple(weight.shape))
        return self.network.add_matrix_multiply(
            self.cast(value, trt.bfloat16), _NONE, w, _TRANSPOSE
        ).get_output(0)

    def patch_embedding(self, pixels: trt.ITensor, kernel: np.ndarray, patch: int) -> trt.ITensor:
        # Keep normalized pixels and patch projection in FP32 to avoid rounding drift.
        kernel_f32 = np.ascontiguousarray(kernel.astype(np.float32))
        self.constants.append(kernel_f32)
        conv = self.network.add_convolution_nd(
            self.cast(pixels, trt.float32),
            kernel_f32.shape[0],
            (patch, patch),
            trt.Weights(kernel_f32),
        )
        conv.stride_nd = (patch, patch)
        return conv.get_output(0)

    def layer_norm(
        self,
        value: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray,
        eps: float,
        output_dtype: trt.DataType,
    ) -> trt.ITensor:
        """Overflow-safe FP32 LayerNorm (scales by max(|x|) before centering and squaring)."""
        rank = len(value.shape)
        axis_mask = 1 << (rank - 1)
        x = self.cast(value, trt.float32)
        maximum = self.network.add_reduce(
            self.unary(x, trt.UnaryOperation.ABS), trt.ReduceOperation.MAX, axis_mask, True
        ).get_output(0)
        scale = self.ew(maximum, self.scalar(1.0, rank, trt.float32), _EW.MAX)
        scaled = self.ew(x, scale, _EW.DIV)
        mean = self.network.add_reduce(scaled, trt.ReduceOperation.AVG, axis_mask, True).get_output(
            0
        )
        centered = self.ew(scaled, mean, _EW.SUB)
        variance = self.network.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, axis_mask, True
        ).get_output(0)
        root_eps = self.ew(self.scalar(math.sqrt(eps), rank, trt.float32), scale, _EW.DIV)
        denom = self.unary(
            self.add(variance, self.mul(root_eps, root_eps)), trt.UnaryOperation.SQRT
        )
        zero = self.scalar(0.0, rank, trt.float32)
        is_zero = self.ew(centered, zero, _EW.EQUAL)
        safe_denom = self.network.add_select(
            self.ew(denom, zero, _EW.EQUAL), self.scalar(1.0, rank, trt.float32), denom
        ).get_output(0)
        normed = self.network.add_select(
            is_zero, zero, self.ew(centered, safe_denom, _EW.DIV)
        ).get_output(0)
        shape = (1,) * (rank - 1) + (weight.size,)
        gamma = self.cast(self.constant(weight, trt.bfloat16, shape), trt.float32)
        beta = self.cast(self.constant(bias, trt.bfloat16, shape), trt.float32)
        return self.cast(self.add(self.mul(normed, gamma), beta), output_dtype)

    def rms_norm(
        self, value: trt.ITensor, weight: np.ndarray, eps: float, output_dtype: trt.DataType
    ) -> trt.ITensor:
        """Overflow-safe FP32 RMSNorm (rescales by max(|x|) before squaring)."""
        rank = len(value.shape)
        axis_mask = 1 << (rank - 1)
        x = self.cast(value, trt.float32)
        maximum = self.network.add_reduce(
            self.unary(x, trt.UnaryOperation.ABS), trt.ReduceOperation.MAX, axis_mask, True
        ).get_output(0)
        scale = self.ew(maximum, self.scalar(1.0, rank, trt.float32), _EW.MAX)
        scaled = self.ew(x, scale, _EW.DIV)
        mean_sq = self.network.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.AVG, axis_mask, True
        ).get_output(0)
        root_eps = self.ew(self.scalar(math.sqrt(eps), rank, trt.float32), scale, _EW.DIV)
        denom = self.unary(self.add(mean_sq, self.mul(root_eps, root_eps)), trt.UnaryOperation.SQRT)
        normed = self.ew(scaled, denom, _EW.DIV)
        shape = (1,) * (rank - 1) + (weight.size,)
        gamma = self.cast(self.constant(weight, trt.bfloat16, shape), trt.float32)
        return self.cast(self.mul(normed, gamma), output_dtype)

    def quick_gelu(self, value: trt.ITensor) -> trt.ITensor:
        x = self.cast(value, trt.float32)
        scaled = self.mul(x, self.scalar(1.702, len(value.shape), trt.float32))
        gate = self.network.add_activation(scaled, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(x, gate)

    def gelu_erf(self, value: trt.ITensor) -> trt.ITensor:
        return self.network.add_activation(
            self.cast(value, trt.float32), trt.ActivationType.GELU_ERF
        ).get_output(0)

    def swiglu(self, gate: trt.ITensor, up: trt.ITensor) -> trt.ITensor:
        gate_f32 = self.cast(gate, trt.float32)
        up_f32 = self.cast(up, trt.float32)
        sigmoid = self.network.add_activation(gate_f32, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(self.mul(gate_f32, sigmoid), up_f32)

    def attention(
        self,
        query: trt.ITensor,
        key: trt.ITensor,
        value: trt.ITensor,
        head_dim: int,
        mask: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """``softmax((q / sqrt(d)) k^T + mask) v`` entirely in FP32."""
        rank = len(query.shape)
        scaled_q = self.mul(
            self.cast(query, trt.float32), self.scalar(head_dim**-0.5, rank, trt.float32)
        )
        scores = self.network.add_matrix_multiply(
            scaled_q, _NONE, self.cast(key, trt.float32), _TRANSPOSE
        ).get_output(0)
        if mask is not None:
            scores = self.add(scores, self.cast(mask, trt.float32))
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << (rank - 1)
        probs = softmax.get_output(0)
        return self.network.add_matrix_multiply(
            probs, _NONE, self.cast(value, trt.float32), _NONE
        ).get_output(0)

    def output(self, value: trt.ITensor, name: str, dtype: trt.DataType | None = None) -> None:
        result = self.cast(value, dtype) if dtype is not None else value
        result.name = name
        self.network.mark_output(result)

    def finish(self, label: str) -> bytes:
        self.config.add_optimization_profile(self.profile)
        plan = self.builder.build_serialized_network(self.network, self.config)
        if plan is None:
            raise RuntimeError(f"Video-LLaVA {label} TensorRT build failed")
        return bytes(plan)


def build_vision(
    config: ModelConfig,
    weights,
    *,
    tower: str,
    drop_cls: bool,
    max_batch: int,
    output_name: str,
    verbose: bool,
) -> bytes:
    """Compile one CLIP ViT tower up to vision_feature_layer plus the shared projector."""
    vision = config.vision
    size, patch = vision.image_size, vision.patch_size
    width, heads, head_dim = vision.hidden_size, vision.num_attention_heads, vision.head_dim
    patches, tokens = vision.num_patches, vision.num_positions
    g = _Graph(verbose)
    n = g.network

    pixels = n.add_input("pixel_values", trt.float32, (-1, 3, size, size))
    g.profile.set_shape(
        "pixel_values",
        (1, 3, size, size),
        (min(4, max_batch), 3, size, size),
        (max_batch, 3, size, size),
    )

    embedded = g.patch_embedding(
        pixels, weights[f"{tower}.embeddings.patch_embedding.weight"], patch
    )
    patch_tokens = g.shuffle(embedded, (-1, patches, width), first=(0, 2, 3, 1))

    # Broadcast class_embedding [1, 1, width] to [B, 1, width] via zero-stride slice.
    batch_dim = n.add_gather(
        n.add_shape(pixels).get_output(0), g.constant(np.array([0], np.int64)), 0
    ).get_output(0)
    cls_shape = n.add_concatenation([batch_dim, g.constant(np.array([1, width], np.int64))])
    cls_shape.axis = 0
    cls_const = g.cast(
        g.constant(weights[f"{tower}.embeddings.class_embedding"], trt.bfloat16, (1, 1, width)),
        trt.float32,
    )
    cls_slice = n.add_slice(cls_const, (0, 0, 0), (1, 1, width), (0, 1, 1))
    cls_slice.set_input(2, cls_shape.get_output(0))
    cls_expanded = cls_slice.get_output(0)

    joined = n.add_concatenation([cls_expanded, patch_tokens])
    joined.axis = 1
    pos = g.cast(
        g.constant(
            weights[f"{tower}.embeddings.position_embedding.weight"],
            trt.bfloat16,
            (1, tokens, width),
        ),
        trt.float32,
    )
    x = g.shuffle(g.add(joined.get_output(0), pos), (-1, width))
    x = g.layer_norm(
        x,
        weights[f"{tower}.pre_layrnorm.weight"],
        weights[f"{tower}.pre_layrnorm.bias"],
        vision.layer_norm_eps,
        trt.float32,
    )

    for layer in range(config.vision_encoder_layers):
        prefix = f"{tower}.encoder.layers.{layer}"
        normed = g.layer_norm(
            x,
            weights[f"{prefix}.layer_norm1.weight"],
            weights[f"{prefix}.layer_norm1.bias"],
            vision.layer_norm_eps,
            trt.float32,
        )
        q, k, v = [
            g.shuffle(
                g.linear_fp16(
                    normed,
                    weights[f"{prefix}.self_attn.{kind}_proj.weight"],
                    weights[f"{prefix}.self_attn.{kind}_proj.bias"],
                ),
                (-1, tokens, heads, head_dim),
                (0, 2, 1, 3),
            )
            for kind in ("q", "k", "v")
        ]
        attended = g.shuffle(g.attention(q, k, v, head_dim), (-1, width), first=(0, 2, 1, 3))
        x = g.add(
            x,
            g.linear_fp16(
                attended,
                weights[f"{prefix}.self_attn.out_proj.weight"],
                weights[f"{prefix}.self_attn.out_proj.bias"],
            ),
        )
        normed = g.layer_norm(
            x,
            weights[f"{prefix}.layer_norm2.weight"],
            weights[f"{prefix}.layer_norm2.bias"],
            vision.layer_norm_eps,
            trt.float32,
        )
        fc1 = g.linear_fp16(
            normed, weights[f"{prefix}.mlp.fc1.weight"], weights[f"{prefix}.mlp.fc1.bias"]
        )
        hidden = g.quick_gelu(fc1)
        x = g.add(
            x,
            g.linear_fp16(
                hidden, weights[f"{prefix}.mlp.fc2.weight"], weights[f"{prefix}.mlp.fc2.bias"]
            ),
        )

    x = g.shuffle(x, (-1, tokens, width))
    out_tokens = tokens
    if drop_cls:
        out_tokens = patches
        slice_size = n.add_concatenation(
            [batch_dim, g.constant(np.array([patches, width], np.int64))]
        )
        slice_size.axis = 0
        sliced = n.add_slice(x, (0, 1, 0), (1, patches, width), (1, 1, 1))
        sliced.set_input(2, slice_size.get_output(0))
        x = sliced.get_output(0)

    flat = g.shuffle(x, (-1, width))
    proj1 = g.gelu_erf(
        g.linear_fp16(
            flat, weights[f"{PROJECTOR}.linear_1.weight"], weights[f"{PROJECTOR}.linear_1.bias"]
        )
    )
    proj2 = g.linear_fp16(
        proj1, weights[f"{PROJECTOR}.linear_2.weight"], weights[f"{PROJECTOR}.linear_2.bias"]
    )
    g.output(g.shuffle(proj2, (-1, out_tokens, config.text.hidden_size)), output_name, trt.float32)
    return g.finish(output_name)


def _rows_to_heads(g: _Graph, x: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    """``[rows, heads * head_dim]`` -> ``[1, heads, rows, head_dim]``."""
    split = g.shuffle(x, (-1, heads, head_dim), (1, 0, 2))
    return g.shuffle(split, (1, heads, -1, head_dim))


def _heads_to_rows(g: _Graph, x: trt.ITensor, width: int) -> trt.ITensor:
    """``[1, heads, rows, head_dim]`` -> ``[rows, heads * head_dim]``."""
    return g.shuffle(x, (-1, width), first=(0, 2, 1, 3))


def _rope(
    g: _Graph,
    x: trt.ITensor,
    heads: int,
    head_dim: int,
    tables: tuple[trt.ITensor, trt.ITensor],
    position_rows: trt.ITensor,
) -> trt.ITensor:
    layer = g.network.add_rotary_embedding(
        _rows_to_heads(g, x, heads, head_dim), tables[0], tables[1], False, head_dim
    )
    layer.set_input(3, position_rows)
    return _heads_to_rows(g, layer.get_output(0), heads * head_dim)


def _mask_4d(g: _Graph, mask: trt.ITensor) -> trt.ITensor:
    shape = g.network.add_shape(mask).get_output(0)
    target = g.network.add_concatenation([g.constant(np.array([1, 1], np.int64)), shape])
    target.axis = 0
    layer = g.network.add_shuffle(mask)
    layer.set_input(1, target.get_output(0))
    return layer.get_output(0)


def build_decoder(
    config: ModelConfig, weights, capacity: int, max_input: int, *, verbose: bool, quant=None
) -> bytes:
    """Compile the Llama-7B prefill/decode engine with fused RoPE, IAttention, and FP32 norms.

    ``quant`` (a ``quantization.QuantContext``) makes the projections it lists FP8.
    """
    text = config.text
    if not 1 <= max_input <= capacity <= text.max_position_embeddings:
        raise ValueError("Video-LLaVA decoder input/cache capacity exceeds checkpoint context")
    g = _Graph(verbose)
    n = g.network
    if quant is not None:
        quant.configure(g.config)
    hidden, d = text.hidden_size, text.head_dim
    heads, kv_heads, kv_width = text.num_attention_heads, text.num_key_value_heads, text.kv_width

    x = n.add_input("inputs_embeds", trt.float32, (-1, hidden))
    position_id = n.add_input("position_id", trt.int32, (-1,))
    additive_mask = n.add_input("attention_mask", trt.float32, (-1, -1))
    opt = min(64, max_input)
    g.profile.set_shape("inputs_embeds", (1, hidden), (opt, hidden), (max_input, hidden))
    g.profile.set_shape("position_id", (1,), (opt,), (max_input,))
    g.profile.set_shape(
        "attention_mask",
        (1, capacity + 1),
        (opt, capacity + opt),
        (max_input, capacity + max_input),
    )

    bool_mask = _mask_4d(g, g.ew(additive_mask, g.scalar(0.0, 2, trt.float32), _EW.EQUAL))
    position_rows = g.shuffle(position_id, (1, -1))
    inv_freq = 1.0 / np.power(
        np.float64(text.rope_theta), np.arange(0, d, 2, dtype=np.float64) / np.float64(d)
    )
    angles = np.arange(capacity, dtype=np.float64)[:, None] * inv_freq[None, :]
    tables = (
        g.cast(g.constant(np.cos(angles).astype(np.float32), trt.float32), trt.bfloat16),
        g.cast(g.constant(np.sin(angles).astype(np.float32), trt.float32), trt.bfloat16),
    )
    q_scale = g.scalar(1.0 / math.sqrt(d), 4, trt.float32)

    for layer in range(text.num_hidden_layers):
        prefix = f"{TEXT}.layers.{layer}"

        def project(value: trt.ITensor, key: str) -> trt.ITensor:
            name = f"{prefix}.{key}"
            if quant is not None and quant.quantized(name):
                return quant.project(n, value, weights[f"{name}.weight"], name)
            return g.linear_bf16(value, weights[f"{name}.weight"])

        normed = g.rms_norm(
            x, weights[f"{prefix}.input_layernorm.weight"], text.rms_norm_eps, trt.bfloat16
        )
        q = _rope(
            g,
            project(normed, "self_attn.q_proj"),
            heads,
            d,
            tables,
            position_rows,
        )
        k = _rope(
            g,
            project(normed, "self_attn.k_proj"),
            kv_heads,
            d,
            tables,
            position_rows,
        )
        v = project(normed, "self_attn.v_proj")
        g.output(k, f"present_k_{layer}")
        g.output(v, f"present_v_{layer}")

        past_k = n.add_input(f"cache_k_{layer}", trt.bfloat16, (capacity, kv_width))
        past_v = n.add_input(f"cache_v_{layer}", trt.bfloat16, (capacity, kv_width))
        keys_cat = n.add_concatenation([past_k, k])
        keys_cat.axis = 0
        vals_cat = n.add_concatenation([past_v, v])
        vals_cat.axis = 0

        q_scaled = g.cast(
            g.mul(g.cast(_rows_to_heads(g, q, heads, d), trt.float32), q_scale), trt.bfloat16
        )
        attn = n.add_attention(
            q_scaled,
            _rows_to_heads(g, keys_cat.get_output(0), kv_heads, d),
            _rows_to_heads(g, vals_cat.get_output(0), kv_heads, d),
            trt.AttentionNormalizationOp.SOFTMAX,
            False,
        )
        attn.decomposable = True
        attn.mask = bool_mask
        attended = _heads_to_rows(g, attn.get_output(0), heads * d)
        attn_out = g.cast(project(attended, "self_attn.o_proj"), trt.float32)
        x = g.add(x, attn_out)

        normed = g.rms_norm(
            x, weights[f"{prefix}.post_attention_layernorm.weight"], text.rms_norm_eps, trt.bfloat16
        )
        gate = project(normed, "mlp.gate_proj")
        up = project(normed, "mlp.up_proj")
        mlp_hidden = g.swiglu(gate, up)
        mlp_out = g.cast(project(mlp_hidden, "mlp.down_proj"), trt.float32)
        x = g.add(x, mlp_out)

    # Slice the final sequence row [L - 1, :] for next-token logits in FP32.
    rows = n.add_gather(
        n.add_shape(x).get_output(0), g.constant(np.array([0], np.int64)), 0
    ).get_output(0)
    last = g.ew(rows, g.constant(np.array([1], np.int64)), _EW.SUB)
    start = n.add_concatenation([last, g.constant(np.array([0], np.int64))])
    start.axis = 0
    tail = n.add_slice(x, (0, 0), (1, hidden), (1, 1))
    tail.set_input(1, start.get_output(0))
    final_hidden = g.rms_norm(
        tail.get_output(0), weights[f"{TEXT}.norm.weight"], text.rms_norm_eps, trt.float32
    )
    g.output(g.linear_fp32(final_hidden, weights[f"{LM_HEAD}.weight"]), "logits", trt.float32)
    return g.finish("decoder")
