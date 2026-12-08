# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed SigLIP, multimodal projector, and Qwen2 graphs."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import PROJECTOR, TEXT, VISION
from .config import ModelConfig




_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


class _Graph:
    def __init__(self, verbose: bool, quant=None):
        self.dtype = trt.float16
        self.quant = quant
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.network = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        self.config = self.builder.create_builder_config()
        self.config.builder_optimization_level = 3
        self.config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        self.config.clear_flag(trt.BuilderFlag.TF32)
        self.profile = self.builder.create_optimization_profile()
        self.constants = []
        if quant is not None:
            # Keep layer names so the plan inspector shows which kernels run.
            self.config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            if quant.has_fp8_weights and _DUAL_GEMM_KNOB in getattr(self.config, "all_build_routes", ""):
                # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
                self.config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.network.add_cast(value, dtype).get_output(0)

    def constant(self, value, dtype=None):
        dtype = self.dtype if dtype is None else dtype
        storage = {trt.int32: np.int32, trt.int64: np.int64, trt.float16: np.float16}.get(dtype, np.float32)
        array = np.ascontiguousarray(value, dtype=storage)
        self.constants.append(array)
        return self.cast(self.network.add_constant(array.shape, array).get_output(0), dtype)

    def scalar(self, value, rank, dtype=None):
        return self.constant(np.full((1,) * rank, value), dtype)

    def shuffle(self, value, shape=None, permutation=None, first=None):
        layer = self.network.add_shuffle(value)
        if first is not None:
            layer.first_transpose = first
        if shape is not None:
            layer.reshape_dims = shape
        if permutation is not None:
            layer.second_transpose = permutation
        return layer.get_output(0)

    def binary(self, left, right, operation):
        return self.network.add_elementwise(left, right, operation).get_output(0)

    def add(self, left, right):
        return self.binary(left, right, trt.ElementWiseOperation.SUM)

    def mul(self, left, right):
        return self.binary(left, right, trt.ElementWiseOperation.PROD)

    def linear(self, value, weights, prefix, bias=False, *, fp32=False):
        """``value [rows, in] @ W[out, in]^T (+ b)`` on a 2-D activation.

        The product is an FP16 GEMM (FP32 accumulation) like the Transformers FP16 model, or an
        FP8 GEMM for a projection the quantization context selects; ``fp32=True`` keeps an FP32
        GEMM (TF32 off) for results beyond the FP16 range, such as the logits. A bias is added
        in FP32.
        """
        weight = weights[prefix + ".weight"]
        if fp32:
            result = self.network.add_matrix_multiply(
                self.cast(value, trt.float32), trt.MatrixOperation.NONE,
                self.cast(self.constant(weight), trt.float32), trt.MatrixOperation.TRANSPOSE).get_output(0)
        elif self.quant is not None and self.quant.should_quantize(prefix):
            result = self.quant.matmul(self.network, value, prefix, weight)
        else:
            result = self.network.add_matrix_multiply(
                self.cast(value, trt.float16), trt.MatrixOperation.NONE,
                self.constant(weight), trt.MatrixOperation.TRANSPOSE).get_output(0)
        if bias:
            result = self.add(self.cast(result, trt.float32),
                              self.cast(self.constant(weights[prefix + ".bias"][None, :]), trt.float32))
        return self.cast(result, value.dtype)

    def patch_embedding(self, pixels, kernel, bias, patch):
        # Pixel normalization and patch projection both stay FP32. The source
        # checkpoint still stores the learned kernel and bias in FP16.
        kernel = np.ascontiguousarray(kernel, dtype=np.float32)
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        self.constants.extend((kernel, bias))
        embed = self.network.add_convolution_nd(
            pixels, len(bias), (patch, patch), kernel, bias,
        )
        embed.stride_nd = (patch, patch)
        return embed.get_output(0)

    def layer_norm(self, value, weights, prefix, eps, output_dtype):
        x = self.cast(value, trt.float32)
        axis = 1 << (len(value.shape) - 1)
        mean = self.network.add_reduce(x, trt.ReduceOperation.AVG, axis, True).get_output(0)
        x = self.binary(x, mean, trt.ElementWiseOperation.SUB)
        variance = self.network.add_reduce(self.mul(x, x), trt.ReduceOperation.AVG, axis, True).get_output(0)
        rank = len(value.shape)
        denominator = self.network.add_unary(
            self.add(variance, self.scalar(eps, rank, trt.float32)), trt.UnaryOperation.SQRT).get_output(0)
        x = self.binary(x, denominator, trt.ElementWiseOperation.DIV)
        shape = (1,) * (rank - 1) + (-1,)
        x = self.mul(x, self.constant(weights[prefix + ".weight"].reshape(shape), trt.float32))
        x = self.add(x, self.constant(weights[prefix + ".bias"].reshape(shape), trt.float32))
        return self.cast(x, output_dtype)

    def rms_norm(self, value, weights, prefix, eps, output_dtype):
        # Qwen2 normalizes in FP32 before applying the learned scale.
        x = self.cast(value, trt.float32)
        mean_square = self.network.add_reduce(self.mul(x, x), trt.ReduceOperation.AVG, 2, True).get_output(0)
        denominator = self.network.add_unary(
            self.add(mean_square, self.scalar(eps, 2, trt.float32)), trt.UnaryOperation.SQRT).get_output(0)
        x = self.binary(x, denominator, trt.ElementWiseOperation.DIV)
        return self.cast(self.mul(x, self.constant(weights[prefix + ".weight"][None, :], trt.float32)), output_dtype)

    def gelu(self, value, *, approximate):
        # Widen before the activation to avoid low-range intermediate products.
        kind = trt.ActivationType.GELU_TANH if approximate else trt.ActivationType.GELU_ERF
        return self.network.add_activation(self.cast(value, trt.float32), kind).get_output(0)

    def swiglu(self, gate, up):
        gate = self.cast(gate, trt.float32)
        up = self.cast(up, trt.float32)
        sigmoid = self.network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(self.mul(gate, sigmoid), up)

    def attention(self, query, key, value, head_dim, mask=None):
        """``softmax(q k^T / sqrt(d) + mask) v`` with FP32 scores, batched over leading axes."""
        rank = len(query.shape)
        scores = self.network.add_matrix_multiply(
            self.cast(query, trt.float32), trt.MatrixOperation.NONE,
            self.cast(key, trt.float32), trt.MatrixOperation.TRANSPOSE).get_output(0)
        scores = self.mul(scores, self.scalar(head_dim ** -0.5, rank, trt.float32))
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << (rank - 1)
        probabilities = softmax.get_output(0)
        return self.network.add_matrix_multiply(
            probabilities, trt.MatrixOperation.NONE, self.cast(value, trt.float32), trt.MatrixOperation.NONE).get_output(0)

    def output(self, value, name, dtype=None):
        result = self.cast(value, dtype) if dtype is not None else value
        result.name = name
        self.network.mark_output(result)

    def finish(self, what: str) -> bytes:
        self.config.add_optimization_profile(self.profile)
        plan = self.builder.build_serialized_network(self.network, self.config)
        if plan is None:
            raise RuntimeError(f"LLaVA-OneVision {what} TensorRT build failed")
        return bytes(plan)


def build_vision(config: ModelConfig, weights, *, max_tiles: int, verbose: bool) -> bytes:
    vision = config.vision
    side, patch, width = vision.patches_per_side, vision.patch_size, vision.hidden_size
    heads, head_dim, patches = vision.num_attention_heads, vision.head_dim, side * side
    g = _Graph(verbose)
    n = g.network
    size = vision.image_size
    pixels = n.add_input("pixel_values", trt.float32, (-1, 3, size, size))
    g.profile.set_shape("pixel_values", (1, 3, size, size), (min(4, max_tiles), 3, size, size),
                        (max_tiles, 3, size, size))
    # The strided VALID convolution discards the six trailing pixels in each dimension.
    prefix = f"{VISION}.embeddings.patch_embedding"
    embedded = g.patch_embedding(pixels, weights[prefix + ".weight"], weights[prefix + ".bias"], patch)
    x = g.shuffle(embedded, (-1, patches, width), first=(0, 2, 3, 1))
    positions = weights[f"{VISION}.embeddings.position_embedding.weight"]
    x = g.shuffle(g.add(x, g.constant(positions[None], trt.float32)), (-1, width))
    for layer in range(vision.num_hidden_layers):
        prefix = f"{VISION}.encoder.layers.{layer}"
        normed = g.layer_norm(x, weights, prefix + ".layer_norm1", vision.layer_norm_eps, g.dtype)
        q, k, v = [g.shuffle(g.linear(normed, weights, f"{prefix}.self_attn.{kind}_proj", True),
                             (-1, patches, heads, head_dim), (0, 2, 1, 3)) for kind in ("q", "k", "v")]
        attended = g.shuffle(g.attention(q, k, v, head_dim), (-1, width), first=(0, 2, 1, 3))
        x = g.add(g.cast(x, trt.float32), g.linear(attended, weights, prefix + ".self_attn.out_proj", True))
        normed = g.layer_norm(x, weights, prefix + ".layer_norm2", vision.layer_norm_eps, trt.float32)
        fc1 = g.linear(normed, weights, prefix + ".mlp.fc1", True)
        hidden = g.gelu(fc1, approximate=True)
        x = g.add(x, g.linear(hidden, weights, prefix + ".mlp.fc2", True))
    # hidden_states[-1] exposes the last encoder block before post_layernorm.
    projected = g.gelu(g.linear(x, weights, f"{PROJECTOR}.linear_1", True), approximate=False)
    x = g.linear(projected, weights, f"{PROJECTOR}.linear_2", True)
    g.output(g.shuffle(x, (-1, patches, config.text.hidden_size)), "image_features", trt.float32)
    return g.finish("vision")


def build_decoder(config: ModelConfig, weights, capacity: int, max_input: int, *, verbose: bool,
                  quant=None) -> bytes:
    text = config.text
    if not 1 <= max_input <= capacity <= text.max_position_embeddings:
        raise ValueError("LLaVA-OneVision decoder input/cache capacity exceeds the checkpoint context")
    g = _Graph(verbose, quant)
    n = g.network
    hidden, d = text.hidden_size, text.head_dim
    heads, kv_heads = text.num_attention_heads, text.num_key_value_heads
    x = n.add_input("inputs_embeds", trt.float32, (-1, hidden))
    cos = n.add_input("rope_cos", trt.float32, (-1, d))
    sin = n.add_input("rope_sin", trt.float32, (-1, d))
    mask = n.add_input("attention_mask", trt.float32, (1, -1, -1))
    opt = min(64, max_input)
    for name, width in (("inputs_embeds", hidden), ("rope_cos", d), ("rope_sin", d)):
        g.profile.set_shape(name, (1, width), (opt, width), (max_input, width))
    g.profile.set_shape("attention_mask", (1, 1, capacity + 1), (1, opt, capacity + opt),
                        (1, max_input, capacity + max_input))
    cos, sin = g.shuffle(cos, (1, -1, d)), g.shuffle(sin, (1, -1, d))
    rotation = g.constant(np.r_[np.arange(d // 2, d), np.arange(d // 2)], trt.int32)
    signs = g.constant(np.r_[-np.ones(d // 2), np.ones(d // 2)].reshape(1, 1, d), trt.float32)
    repeat = g.constant(np.repeat(np.arange(kv_heads), heads // kv_heads), trt.int32)

    def rotary(value):
        # q * cos + rotate_half(q) * sin, rotate_half(q) = cat(-q[d/2:], q[:d/2]).
        value = g.cast(value, trt.float32)
        rotated = g.mul(n.add_gather(value, rotation, 2).get_output(0), signs)
        return g.add(g.mul(value, cos), g.mul(rotated, sin))

    for layer in range(text.num_hidden_layers):
        prefix = f"{TEXT}.layers.{layer}"
        normed = g.rms_norm(x, weights, prefix + ".input_layernorm", text.rms_norm_eps, g.dtype)
        q, k, v = [g.shuffle(g.linear(normed, weights, f"{prefix}.self_attn.{kind}_proj", True),
                             (-1, count, d), (1, 0, 2))
                   for kind, count in (("q", heads), ("k", kv_heads), ("v", kv_heads))]
        q, k = rotary(q), g.cast(rotary(k), g.dtype)
        g.output(k, f"present_k_{layer}")
        g.output(v, f"present_v_{layer}")
        cached = []
        for kind, current in (("k", k), ("v", v)):
            past = n.add_input(f"cache_{kind}_{layer}", g.dtype, (kv_heads, capacity, d))
            joined = n.add_concatenation([past, current])
            joined.axis = 1
            cached.append(n.add_gather(joined.get_output(0), repeat, 0).get_output(0))
        attended = g.shuffle(g.attention(q, cached[0], cached[1], d, mask), (-1, heads * d), None, (1, 0, 2))
        x = g.add(x, g.linear(attended, weights, prefix + ".self_attn.o_proj"))
        normed = g.rms_norm(x, weights, prefix + ".post_attention_layernorm", text.rms_norm_eps, trt.float32)
        gate = g.linear(normed, weights, prefix + ".mlp.gate_proj")
        up = g.linear(normed, weights, prefix + ".mlp.up_proj")
        x = g.add(x, g.linear(g.swiglu(gate, up), weights, prefix + ".mlp.down_proj"))
    # Only the last row's logits are needed: slice [L-1, 0] .. [L-1, hidden).
    rows = n.add_gather(n.add_shape(x).get_output(0), g.constant([0], trt.int64), 0).get_output(0)
    last = g.binary(rows, g.constant([1], trt.int64), trt.ElementWiseOperation.SUB)
    start = n.add_concatenation([last, g.constant([0], trt.int64)])
    start.axis = 0
    tail = n.add_slice(x, (0, 0), (1, hidden), (1, 1))
    tail.set_input(1, start.get_output(0))
    x = g.rms_norm(tail.get_output(0), weights, f"{TEXT}.norm", text.rms_norm_eps, trt.float32)
    g.output(g.linear(x, weights, f"{TEXT}.embed_tokens", fp32=True), "logits")
    return g.finish("decoder")
