# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mllama graphs built directly with the TensorRT Python API.

The vision engine runs the tiled Mllama vision model for one image: patch
embedding, the gated tile and position embeddings, the 32 local and 8 gated
global layers over every tile at once (rows padded to a multiple of eight, with
the reference's padding-to-padding attention mask), the concatenation of the
final and intermediate local features, the multimodal projector, and the key
and value projections of every decoder cross-attention layer. Image keys and
values are computed once per request instead of at every decoder step.

The decoder engine runs the language model for prefill and decode over token
ids. Self-attention layers read a fixed K/V cache the C++ owner places rows in;
cross-attention layers read the image keys and values. The owner supplies the
RoPE rows, the additive causal mask, which rows attend to the image, and how
many image keys are real (``vision_tokens``); the rest belong to padding tiles.
"""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .config import TORCH_LAYER_NORM_EPS, ModelConfig
from .quantization import CROSS_ATTENTION_PROJECTIONS, SELF_ATTENTION_PROJECTIONS

# Hugging Face projection stem under ``layers.N.`` -> activation-scale stem.
_STEMS = dict(SELF_ATTENTION_PROJECTIONS + CROSS_ATTENTION_PROJECTIONS)

# torch.finfo(torch.float32).min: the reference's additive mask value.
_FLOAT32_MIN = float(np.finfo(np.float32).min)


def bf16_bits(value: np.ndarray) -> np.ndarray:
    """Round float32 to bfloat16 (nearest even) and return the 16-bit patterns."""
    bits = np.ascontiguousarray(value, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype(np.uint16)


class _Graph:
    def __init__(self, verbose: bool, workspace: int):
        self.dtype = trt.bfloat16
        self.logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        self.builder = trt.Builder(self.logger)
        self.network = self.builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        self.config = self.builder.create_builder_config()
        self.config.builder_optimization_level = 3
        self.config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)
        self.profile = self.builder.create_optimization_profile()
        self.constants = []

    def cast(self, value, dtype):
        return value if value.dtype == dtype else self.network.add_cast(value, dtype).get_output(0)

    def constant(self, value, dtype=None):
        """A constant stored in ``dtype`` (default BF16); BF16 is rounded on the host."""
        dtype = self.dtype if dtype is None else dtype
        if dtype == trt.bfloat16:
            bits = bf16_bits(value)
            self.constants.append(bits)
            weights = trt.Weights(trt.bfloat16, bits.ctypes.data, bits.size)
            return self.network.add_constant(bits.shape, weights).get_output(0)
        storage = {trt.int32: np.int32, trt.float32: np.float32}[dtype]
        array = np.ascontiguousarray(value, dtype=storage)
        self.constants.append(array)
        return self.network.add_constant(array.shape, array).get_output(0)

    def scalar(self, value, rank, dtype=None):
        return self.constant(np.full((1,) * rank, value, np.float32), dtype)

    def reshape(self, value, shape, permutation=None, first=None):
        layer = self.network.add_shuffle(value)
        if first is not None:
            layer.first_transpose = first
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

    def concat(self, values, axis):
        layer = self.network.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def matmul(self, left, right, transpose_right=False):
        operation = trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(left, trt.MatrixOperation.NONE,
                                                right, operation).get_output(0)

    def linear(self, value, weight, bias=None):
        """``value @ weight.T (+ bias)`` with a [out, in] weight, as ``nn.Linear``."""
        result = self.matmul(value, self.constant(weight), True)
        if bias is not None:
            shape = (1,) * (len(value.shape) - 1) + (bias.shape[0],)
            result = self.add(result, self.constant(bias.reshape(shape)))
        return result

    def linear_fp32(self, value, weight):
        """``value @ weight.T`` as an FP32 GEMM with an FP32 weight and output."""
        return self.matmul(self.cast(value, trt.float32), self.constant(weight, trt.float32), True)

    def mean(self, value):
        axis = len(value.shape) - 1
        return self.network.add_reduce(value, trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)

    def _root(self, value, eps):
        epsilon = self.scalar(eps, len(value.shape), trt.float32)
        return self.network.add_unary(self.add(value, epsilon), trt.UnaryOperation.SQRT).get_output(0)

    def layer_norm(self, value, weight, bias, eps):
        """``nn.LayerNorm`` over the last axis, computed in FP32."""
        rank = len(value.shape)
        x = self.cast(value, trt.float32)
        x = self.binary(x, self.mean(x), trt.ElementWiseOperation.SUB)
        x = self.binary(x, self._root(self.mean(self.mul(x, x)), eps), trt.ElementWiseOperation.DIV)
        shape = (1,) * (rank - 1) + (weight.shape[0],)
        x = self.mul(x, self.constant(weight.reshape(shape), trt.float32))
        return self.cast(self.add(x, self.constant(bias.reshape(shape), trt.float32)), self.dtype)

    def rms_norm(self, value, weight, eps):
        """Llama RMSNorm: normalize in FP32, cast to the activation type, then scale."""
        rank = len(value.shape)
        x = self.cast(value, trt.float32)
        x = self.binary(x, self._root(self.mean(self.mul(x, x)), eps), trt.ElementWiseOperation.DIV)
        shape = (1,) * (rank - 1) + (weight.shape[0],)
        return self.mul(self.cast(x, self.dtype), self.constant(weight.reshape(shape)))

    def activation(self, value, kind):
        x = self.cast(value, trt.float32)
        if kind == "silu":
            sigmoid = self.network.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
            x = self.mul(x, sigmoid)
        else:
            x = self.network.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)
        return self.cast(x, self.dtype)

    def attention(self, query, key, value, head_dim, mask=None):
        """Eager attention: FP32 scores and softmax, as the FP32 reference."""
        scores = self.matmul(self.cast(query, trt.float32), self.cast(key, trt.float32), True)
        scores = self.mul(scores, self.scalar(head_dim ** -0.5, 3, trt.float32))
        if mask is not None:
            scores = self.add(scores, mask)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 2
        return self.matmul(self.cast(softmax.get_output(0), self.dtype), value)

    def heads(self, value, count, head_dim):
        """[rows, count * head_dim] -> [count, rows, head_dim]."""
        return self.reshape(value, (-1, count, head_dim), (1, 0, 2))

    def merge_heads(self, value, width):
        return self.reshape(value, (-1, width), first=(1, 0, 2))

    def output(self, value, name, dtype=None):
        result = self.cast(value, dtype) if dtype is not None else value
        result.name = name
        self.network.mark_output(result)

    def finish(self, what: str) -> bytes:
        self.config.add_optimization_profile(self.profile)
        plan = self.builder.build_serialized_network(self.network, self.config)
        if plan is None:
            raise RuntimeError(f"Mllama {what} TensorRT build failed")
        return bytes(plan)


def _tanh(value) -> float:
    return float(np.tanh(np.float32(np.asarray(value, np.float32).reshape(-1)[0])))


def build_vision(config: ModelConfig, weights, *, verbose: bool = False) -> bytes:
    """Tiled vision model, projector and cross-attention K/V for one image.

    Inputs: ``pixel_values`` [tiles, 3, size, size] (normalized, padding tiles
    zero), ``aspect_ratio_id`` [1] and ``aspect_ratio_mask`` [tiles], as the
    reference processor produces them. Outputs ``cross_k_{layer}`` and
    ``cross_v_{layer}`` [kv_heads, tiles * patches, head_dim] per cross-attention layer.
    """
    vision, text = config.vision, config.text
    width, tiles, grid, patch = vision.hidden_size, vision.max_num_tiles, vision.grid, vision.patch_size
    patches, padded = vision.num_patches, vision.padded_patches
    rows = tiles * padded
    g = _Graph(verbose, 8 << 30)
    n = g.network
    pixels = n.add_input("pixel_values", trt.float32, (tiles, 3, vision.image_size, vision.image_size))
    ratio = n.add_input("aspect_ratio_id", trt.int32, (1,))
    tile_mask = n.add_input("aspect_ratio_mask", trt.int32, (tiles,))

    def w(name):
        return weights[f"vision.{name}"]

    # Non-overlapping patches flattened as (channel, row, column): the stride-P
    # convolution becomes one matrix product with the reshaped kernel.
    flat = g.reshape(g.reshape(g.cast(pixels, g.dtype), (tiles, 3, grid, patch, grid, patch),
                               (0, 2, 4, 1, 3, 5)), (tiles * grid * grid, 3 * patch * patch))
    x = g.reshape(g.linear(flat, w("patch_embedding.weight").reshape(width, -1)),
                  (tiles, grid * grid, width))

    def tile_table(prefix):
        # MllamaPrecomputedAspectRatioEmbedding: embedding[id] * tanh(gate), per tile.
        table = w(f"{prefix}.embedding.weight") * np.float32(_tanh(w(f"{prefix}.gate")))
        row = n.add_gather(g.constant(table), ratio, 0).get_output(0)
        return g.reshape(row, (tiles, 1, width))

    x = g.add(x, tile_table("pre_tile_positional_embedding"))
    cls = np.broadcast_to(w("class_embedding").reshape(1, 1, width), (tiles, 1, width))
    x = g.concat([g.constant(cls), x], 1)
    gate = _tanh(w("gated_positional_embedding.gate"))
    position = (np.float32(1.0) - np.float32(gate)) * w("gated_positional_embedding.embedding")
    x = g.add(x, g.constant(position.reshape(1, patches, width)))
    tile_position = w("gated_positional_embedding.tile_embedding.weight") * np.float32(gate)
    gathered = n.add_gather(g.constant(tile_position), ratio, 0).get_output(0)
    x = g.add(x, g.reshape(gathered, (tiles, patches, width)))
    x = g.layer_norm(x, w("layernorm_pre.weight"), w("layernorm_pre.bias"), TORCH_LAYER_NORM_EPS)
    x = g.concat([x, g.constant(np.zeros((tiles, padded - patches, width), np.float32))], 1)
    x = g.reshape(x, (rows, width))

    # _prepare_aspect_ratio_attention_mask: a row is padding when its tile is
    # padding or it is one of the rows added per tile; only padding-to-padding
    # pairs are masked.
    real_patch = g.constant(np.r_[np.ones(patches), np.zeros(padded - patches)].reshape(1, padded),
                            trt.float32)
    valid = g.mul(g.reshape(g.cast(tile_mask, trt.float32), (tiles, 1)), real_patch)
    pad = g.binary(g.scalar(1.0, 2, trt.float32), g.reshape(valid, (rows, 1)),
                   trt.ElementWiseOperation.SUB)
    mask = g.mul(g.mul(pad, g.reshape(pad, (1, rows))), g.scalar(_FLOAT32_MIN, 2, trt.float32))
    mask = g.reshape(mask, (1, rows, rows))

    heads, head_dim = vision.attention_heads, vision.head_dim

    def layer(x, prefix, gated):
        def lw(name):
            return w(f"{prefix}.{name}")

        norm = g.layer_norm(x, lw("input_layernorm.weight"), lw("input_layernorm.bias"), vision.norm_eps)
        q, k, v = [g.heads(g.linear(norm, lw(f"self_attn.{kind}_proj.weight")), heads, head_dim)
                   for kind in ("q", "k", "v")]
        attended = g.linear(g.merge_heads(g.attention(q, k, v, head_dim, mask), width),
                            lw("self_attn.o_proj.weight"))
        if gated:
            attended = g.mul(attended, g.scalar(_tanh(lw("gate_attn")), 2))
        x = g.add(x, attended)
        norm = g.layer_norm(x, lw("post_attention_layernorm.weight"), lw("post_attention_layernorm.bias"),
                            vision.norm_eps)
        hidden = g.activation(g.linear(norm, lw("mlp.fc1.weight"), lw("mlp.fc1.bias")), "gelu")
        hidden = g.linear(hidden, lw("mlp.fc2.weight"), lw("mlp.fc2.bias"))
        if gated:
            hidden = g.mul(hidden, g.scalar(_tanh(lw("gate_ffn")), 2))
        return g.add(x, hidden)

    # Intermediate feature ``i`` is the input of local layer ``i``, as in Meta's
    # reference and transformers up to 4.54. Later transformers releases take the
    # output of layer ``i``, which shifts every feature block by one layer.
    intermediate = {}
    for index in range(vision.num_hidden_layers):
        if index in vision.intermediate_layers_indices:
            intermediate[index] = x
        x = layer(x, f"transformer.layers.{index}", False)
    x = g.layer_norm(x, w("layernorm_post.weight"), w("layernorm_post.bias"), TORCH_LAYER_NORM_EPS)
    x = g.add(g.reshape(x, (tiles, padded, width)), tile_table("post_tile_positional_embedding"))
    x = g.reshape(x, (rows, width))
    for index in range(vision.num_global_layers):
        x = layer(x, f"global_transformer.layers.{index}", True)

    def unpad(value):
        value = g.reshape(value, (tiles, padded, width))
        return n.add_slice(value, (0, 0, 0), (tiles, patches, width), (1, 1, 1)).get_output(0)

    # The reference stacks the intermediate states on a new last axis, so its
    # 7680 features are the final state followed by (channel, layer) pairs.
    # Concatenating the states and permuting the projector columns to match is
    # the same product.
    count = len(vision.intermediate_layers_indices)
    features = g.concat([unpad(x)] + [unpad(intermediate[i]) for i in vision.intermediate_layers_indices], 2)
    features = g.reshape(features, (tiles * patches, width * (count + 1)))
    projector = weights["projector.weight"]
    columns = np.concatenate([np.arange(width)] + [width + np.arange(width) * count + k for k in range(count)])
    states = g.linear(features, projector[:, columns], weights["projector.bias"])

    kv_heads, d = text.num_key_value_heads, text.head_dim
    for index in text.cross_attention_layers:
        prefix = f"text.layers.{index}.cross_attn"
        key = g.reshape(g.linear(states, weights[f"{prefix}.k_proj.weight"]), (-1, kv_heads, d))
        key = g.reshape(g.rms_norm(key, weights[f"{prefix}.k_norm.weight"], text.rms_norm_eps),
                        (-1, kv_heads, d), (1, 0, 2))
        value = g.heads(g.linear(states, weights[f"{prefix}.v_proj.weight"]), kv_heads, d)
        g.output(key, f"cross_k_{index}")
        g.output(value, f"cross_v_{index}")
    return g.finish("vision")


def build_decoder(config: ModelConfig, weights, capacity: int, *, verbose: bool = False,
                  quant=None) -> bytes:
    """Language model prefill/decode over a fixed cache; new K/V rows and last-row logits.

    ``quant`` (a ``quantization.QuantContext``) makes the listed projections FP8.

    ``attention_mask`` is [1, rows, capacity + rows]; cache slots that hold no
    token yet are masked by the caller. ``cross_attention_rows`` [rows, 1] is 1
    for rows at or after the image token: the reference masks every image key of
    the other rows to zero (a uniform average) and zeroes their MLP output.
    """
    text, vision = config.text, config.vision
    if not 1 <= capacity <= text.max_position_embeddings:
        raise ValueError("Mllama sequence capacity exceeds the text context")
    g = _Graph(verbose, 4 << 30)
    if quant is not None:
        quant.configure(g.config)
    n, d = g.network, text.head_dim
    keys = vision.num_vision_tokens
    heads, kv_heads = text.num_attention_heads, text.num_key_value_heads

    ids = n.add_input("input_ids", trt.int32, (-1,))
    cos = n.add_input("rope_cos", trt.float32, (-1, d))
    sin = n.add_input("rope_sin", trt.float32, (-1, d))
    mask = n.add_input("attention_mask", trt.float32, (1, -1, -1))
    active = n.add_input("cross_attention_rows", trt.float32, (-1, 1))
    tokens = n.add_input("vision_tokens", trt.int32, (1,))
    opt = min(64, capacity)
    g.profile.set_shape("input_ids", (1,), (opt,), (capacity,))
    for name, columns in (("rope_cos", d), ("rope_sin", d), ("cross_attention_rows", 1)):
        g.profile.set_shape(name, (1, columns), (opt, columns), (capacity, columns))
    g.profile.set_shape("attention_mask", (1, 1, capacity + 1), (1, opt, capacity + opt),
                        (1, capacity, 2 * capacity))

    x = n.add_gather(g.constant(weights["text.embed_tokens.weight"]), ids, 0).get_output(0)
    cos, sin = g.reshape(cos, (1, -1, d)), g.reshape(sin, (1, -1, d))
    rotate = g.constant(np.r_[np.arange(d // 2, d), np.arange(d // 2)], trt.int32)
    signs = g.constant(np.r_[-np.ones(d // 2), np.ones(d // 2)].reshape(1, 1, d), trt.float32)
    repeat = g.constant(np.repeat(np.arange(kv_heads), heads // kv_heads), trt.int32)

    # Image keys past vision_tokens belong to padding tiles. A row that attends
    # the image masks them with the reference's float32 minimum; a row before
    # the image token adds zero to every key.
    position = g.constant(np.arange(keys).reshape(1, keys), trt.int32)
    padding = g.binary(position, g.reshape(tokens, (1, 1)), trt.ElementWiseOperation.LESS)
    padding = n.add_select(padding, g.scalar(0.0, 2, trt.float32),
                           g.scalar(_FLOAT32_MIN, 2, trt.float32)).get_output(0)
    cross_mask = g.reshape(g.mul(active, padding), (1, -1, keys))
    row_gate = g.cast(active, g.dtype)

    def rotary(value):
        value = g.cast(value, trt.float32)
        rotated = g.mul(n.add_gather(value, rotate, 2).get_output(0), signs)
        return g.cast(g.add(g.mul(value, cos), g.mul(rotated, sin)), g.dtype)

    def project(value, index, key):
        """``value @ W.T`` for projection ``key`` of layer ``index``; FP8 when the recipe lists it."""
        weight = weights[f"text.layers.{index}.{key}.weight"]
        name = f"layer.{index}.{_STEMS[key]}"
        if quant is None or not quant.quantized(name):
            return g.linear(value, weight)
        return quant.project(n, value, weight, name)

    def mlp(norm, index):
        gate = g.activation(project(norm, index, "mlp.gate_proj"), "silu")
        up = project(norm, index, "mlp.up_proj")
        return project(g.mul(gate, up), index, "mlp.down_proj")

    for index in range(text.num_hidden_layers):
        prefix = f"text.layers.{index}"
        norm = g.rms_norm(x, weights[f"{prefix}.input_layernorm.weight"], text.rms_norm_eps)
        if index in text.cross_attention_layers:
            attn = f"{prefix}.cross_attn"
            q = g.reshape(project(norm, index, "cross_attn.q_proj"), (-1, heads, d))
            q = g.reshape(g.rms_norm(q, weights[f"{attn}.q_norm.weight"], text.rms_norm_eps),
                          (-1, heads, d), (1, 0, 2))
            image = [n.add_gather(n.add_input(f"cross_{kind}_{index}", g.dtype, (kv_heads, keys, d)),
                                  repeat, 0).get_output(0) for kind in ("k", "v")]
            attended = project(g.merge_heads(g.attention(q, image[0], image[1], d, cross_mask),
                                             heads * d), index, "cross_attn.o_proj")
            x = g.add(x, g.mul(attended, g.scalar(_tanh(weights[f"{prefix}.cross_attn_attn_gate"]), 2)))
            norm = g.rms_norm(x, weights[f"{prefix}.post_attention_layernorm.weight"], text.rms_norm_eps)
            hidden = g.mul(mlp(norm, index), row_gate)
            x = g.add(x, g.mul(hidden, g.scalar(_tanh(weights[f"{prefix}.cross_attn_mlp_gate"]), 2)))
            continue
        q, k, v = [g.heads(project(norm, index, f"self_attn.{kind}_proj"), count, d)
                   for kind, count in (("q", heads), ("k", kv_heads), ("v", kv_heads))]
        q, k = rotary(q), rotary(k)
        g.output(k, f"present_k_{index}")
        g.output(v, f"present_v_{index}")
        cached = []
        for kind, current in (("k", k), ("v", v)):
            past = n.add_input(f"cache_{kind}_{index}", g.dtype, (kv_heads, capacity, d))
            cached.append(n.add_gather(g.concat([past, current], 1), repeat, 0).get_output(0))
        attended = g.merge_heads(g.attention(q, cached[0], cached[1], d, mask), heads * d)
        x = g.add(x, project(attended, index, "self_attn.o_proj"))
        norm = g.rms_norm(x, weights[f"{prefix}.post_attention_layernorm.weight"], text.rms_norm_eps)
        x = g.add(x, mlp(norm, index))
    shape = n.add_shape(x).get_output(0)
    first = n.add_slice(shape, (0,), (1,), (1,)).get_output(0)
    one = n.add_constant((1,), np.ones(1, np.int64)).get_output(0)
    last = g.cast(g.binary(first, one, trt.ElementWiseOperation.SUB), trt.int32)
    x = n.add_gather(x, last, 0).get_output(0)
    x = g.rms_norm(x, weights["text.norm.weight"], text.rms_norm_eps)
    # The language-model head is an FP32 GEMM. BF16 logits are 0.125 apart at
    # typical top logits (16 to 32), which turns FP32 near ties into exact ties.
    g.output(g.linear_fp32(x, weights["lm_head.weight"]), "logits")
    return g.finish("decoder")
