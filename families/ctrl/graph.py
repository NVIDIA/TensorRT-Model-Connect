# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT decoder graph of ``CTRLLMHeadModel`` with a fixed-capacity native KV cache.

One engine carries two optimization profiles over the same weights: profile 0
prefills a prefix of up to the cache capacity in one launch, profile 1 decodes one
token. Tensor contract (``Sq`` = tokens in the launch, ``C`` = cache capacity):

  inputs   token_id, position_id         int32 [Sq]
           cache_write_indices           int32 [1]   first cache row written
           key_value_lengths             int32 [1]   valid rows after the write
           key_positions                 int32 [R]   0..R-1, valid rows <= R <= C
           cache_k_<i>, cache_v_<i>      float32 [1, n_head, C, head_dim]
  outputs  logits                        float32 [1, vocab], last position only
           present_k_<i>, present_v_<i>  alias cache_k_<i>, cache_v_<i>

CTRL scales the token embedding, adds grouped sinusoidal positions, and uses
pre-norm attention and ReLU feed-forward blocks with a final LayerNorm. The LM
head shares the token embedding and has a learned bias.

The weights, the projections, the ReLU feed-forward and the language-head product run in
the build precision (fp16 by default, bf16 or float32). The residual stream, the layer
norms, the attention scores, softmax and weighted sum, the KV cache and the logits stay
float32 in every precision, so the engine inputs and outputs are the same for every
precision. TF32 is disabled.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import tensorrt as trt

from .config import CtrlConfig
from .positions import positional_encoding

# Tactic-selection points; any length up to the capacity is valid.
PREFILL_TOKENS_OPTIMUM = 64
ACTIVE_KEY_ROWS_OPTIMUM = 256
# A masked score; its probability is exactly zero after the softmax.
_MASKED_SCORE = -1.0e30
PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}


class _Network:
    """Network-building helpers; keeps every host constant alive until serialization.

    ``dtype`` is the compute type of the weights and projections.
    """

    def __init__(
        self, network: trt.INetworkDefinition, dtype: trt.DataType = trt.float32, quant_ctx=None
    ) -> None:
        self.network = network
        self.dtype = dtype
        self.quant = quant_ctx
        self._arrays: list[np.ndarray] = []

    def constant(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.asarray(values)
        if shape is not None:
            array = array.reshape(shape)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._arrays.append(array)
        return self.network.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def weight(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        """A constant in the compute type (bf16 through a cast that TensorRT folds at build)."""
        if self.dtype == trt.float16:
            return self.constant(np.asarray(values, dtype=np.float16), shape)
        return self.cast(self.constant(np.asarray(values, dtype=np.float32), shape), self.dtype)

    def scalar(self, value: float, rank: int) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.network.add_elementwise(a, b, op).get_output(0)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(
        self, tensor: trt.ITensor, weight: np.ndarray, bias: np.ndarray, name: str = ""
    ) -> trt.ITensor:
        """PyTorch Linear (``[out, in]`` weight) in the compute type; returns the compute type."""
        tensor = self.cast(tensor, self.dtype)
        if self.quant is not None and self.quant.should_quantize(name):
            product = self.quant.matmul(self.network, tensor, name, weight)
        else:
            product = self.network.add_matrix_multiply(
                tensor, trt.MatrixOperation.NONE, self.weight(weight), trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        return self.add(product, self.weight(bias, (1, -1)))

    def layer_norm(
        self, tensor: trt.ITensor, weight: np.ndarray, bias: np.ndarray, eps: float
    ) -> trt.ITensor:
        """``nn.LayerNorm`` over the last axis of ``[Sq, n_embd]`` (biased variance)."""
        layer = self.network.add_normalization(
            tensor, self.constant(weight, (1, -1)), self.constant(bias, (1, -1)), 1 << 1
        )
        layer.epsilon = eps
        return layer.get_output(0)


def _rows_to_heads(net: _Network, tensor: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    """``[Sq, heads * D]`` -> ``[1, heads, Sq, D]``."""
    layer = net.network.add_shuffle(tensor)
    layer.reshape_dims = (1, -1, heads, head_dim)
    layer.second_transpose = (0, 2, 1, 3)
    return layer.get_output(0)


def _heads_to_rows(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    """``[1, heads, Sq, D]`` -> ``[Sq, heads * D]``."""
    layer = net.network.add_shuffle(tensor)
    layer.first_transpose = (0, 2, 1, 3)
    layer.reshape_dims = (-1, width)
    return layer.get_output(0)


def _active_rows(net: _Network, cache: trt.ITensor, key_positions: trt.ITensor) -> trt.ITensor:
    """The first ``len(key_positions)`` rows of a ``[1, heads, C, D]`` cache."""
    shape = net.network.add_shape(cache).get_output(0)
    leading = net.network.add_slice(shape, start=(0,), shape=(2,), stride=(1,)).get_output(0)
    trailing = net.network.add_slice(shape, start=(3,), shape=(1,), stride=(1,)).get_output(0)
    rows = net.network.add_shape(key_positions).get_output(0)
    size = net.network.add_concatenation([leading, rows, trailing])
    size.axis = 0
    layer = net.network.add_slice(
        cache, start=(0, 0, 0, 0), shape=(1, 1, 1, 1), stride=(1, 1, 1, 1)
    )
    layer.set_input(2, size.get_output(0))
    return layer.get_output(0)


def _attention_masks(
    net: _Network,
    token_id: trt.ITensor,
    cache_write_indices: trt.ITensor,
    key_value_lengths: trt.ITensor,
    key_positions: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor]:
    """BOOL causal mask ``[1, 1, Sq, R]`` and valid-row mask ``[1, 1, R, 1]``."""
    network = net.network
    query_count = network.add_shape(token_id).get_output(0)
    query_iota = network.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
    query_iota.set_input(0, query_count)
    query_iota.set_input(1, net.constant(np.array(0, dtype=np.int32)))
    query_iota.set_input(2, net.constant(np.array([1], dtype=np.int32)))
    # Query i sits at cache row write_index + i and may read rows <= that row.
    limits = net.add(
        net.add(query_iota.get_output(0), cache_write_indices),
        net.constant(np.array([1], dtype=np.int32)),
    )
    keys = net.reshape(key_positions, (1, 1, 1, -1))
    causal = net.binary(keys, net.reshape(limits, (1, 1, -1, 1)), trt.ElementWiseOperation.LESS)
    valid = net.reshape(key_value_lengths, (1, 1, 1, 1))
    mask = net.binary(
        causal, net.binary(keys, valid, trt.ElementWiseOperation.LESS), trt.ElementWiseOperation.AND
    )
    rows = net.binary(
        net.reshape(key_positions, (1, 1, -1, 1)), valid, trt.ElementWiseOperation.LESS
    )
    return mask, rows


def _attention(
    net: _Network,
    config: CtrlConfig,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    masks: tuple[trt.ITensor, trt.ITensor],
) -> trt.ITensor:
    """Causal attention of ``[1, H, Sq, D]`` queries over ``[1, H, R, D]`` cache rows."""
    mask, valid_rows = masks
    zero = net.scalar(0.0, 4)
    # Rows past the valid length may hold stale or never-written data; zero them so
    # that a masked row cannot carry NaN into the probability-weighted sum.
    keys = net.network.add_select(valid_rows, keys, zero).get_output(0)
    values = net.network.add_select(valid_rows, values, zero).get_output(0)
    scores = net.network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, keys, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    # The reference divides the scores by sqrt(head_dim) before masking; so does this graph.
    scores = net.binary(
        scores, net.scalar(math.sqrt(config.head_dim), 4), trt.ElementWiseOperation.DIV
    )
    scores = net.network.add_select(mask, scores, net.scalar(_MASKED_SCORE, 4)).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 3
    return net.network.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, values, trt.MatrixOperation.NONE
    ).get_output(0)


def _block(
    net: _Network,
    config: CtrlConfig,
    weights: dict[str, np.ndarray],
    index: int,
    hidden: trt.ITensor,
    caches: tuple[trt.ITensor, trt.ITensor],
    io: dict,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    prefix = f"transformer.h.{index}."

    def linear(tensor: trt.ITensor, name: str) -> trt.ITensor:
        return net.linear(
            tensor,
            weights[prefix + name + ".weight"],
            weights[prefix + name + ".bias"],
            prefix + name,
        )

    def normalize(tensor: trt.ITensor, name: str) -> trt.ITensor:
        return net.layer_norm(
            tensor, weights[prefix + name + ".weight"], weights[prefix + name + ".bias"], 1e-6
        )

    normed = normalize(hidden, "layernorm1")
    query, key, value = (
        _rows_to_heads(
            net,
            net.cast(linear(normed, "multi_head_attention." + name), trt.float32),
            config.n_head,
            config.head_dim,
        )
        for name in ("Wq", "Wk", "Wv")
    )
    updates = []
    for cache, rows in zip(caches, (key, value)):
        update = net.network.add_kv_cache_update(
            cache, rows, io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not create the CTRL KV-cache update")
        updates.append(update.get_output(0))
    active = [_active_rows(net, cache, io["key_positions"]) for cache in updates]
    context = _attention(net, config, query, active[0], active[1], io["masks"])
    attended = linear(_heads_to_rows(net, context, config.n_embd), "multi_head_attention.dense")
    residual = net.add(hidden, net.cast(attended, trt.float32))
    inner = linear(normalize(residual, "layernorm2"), "ffn.0")
    activated = net.network.add_activation(inner, trt.ActivationType.RELU).get_output(0)
    output = net.cast(linear(activated, "ffn.2"), trt.float32)
    return net.add(residual, output), updates[0], updates[1]


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.binary(
        shape, net.constant(np.array([1, width], dtype=np.int64)), trt.ElementWiseOperation.SUB
    )
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def build_engine(
    config: CtrlConfig,
    weights: dict[str, np.ndarray],
    *,
    max_cache_length: int,
    verbose: bool,
    precision: str = "fp32",
    quant_ctx=None,
) -> bytes:
    """Serialize the prefill / decode engine for a cache of ``max_cache_length`` rows."""
    if not 1 <= max_cache_length <= config.n_positions:
        raise ValueError("CTRL cache capacity must be within n_positions")
    if precision not in PRECISIONS:
        raise ValueError(f"CTRL precision must be one of {sorted(PRECISIONS)}, got {precision!r}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    # The checkpoint and the reference are float32; TF32 would round every float32 product.
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    net = _Network(network, PRECISIONS[precision], quant_ctx)

    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    cache_write_indices = network.add_input("cache_write_indices", trt.int32, (1,))
    key_value_lengths = network.add_input("key_value_lengths", trt.int32, (1,))
    key_positions = network.add_input("key_positions", trt.int32, (-1,))
    cache_shape = (1, config.n_head, max_cache_length, config.head_dim)
    caches = [
        (
            network.add_input(f"cache_k_{index}", trt.float32, cache_shape),
            network.add_input(f"cache_v_{index}", trt.float32, cache_shape),
        )
        for index in range(config.n_layer)
    ]
    prefill_optimum = min(PREFILL_TOKENS_OPTIMUM, max_cache_length)
    rows_optimum = min(ACTIVE_KEY_ROWS_OPTIMUM, max_cache_length)
    for minimum, optimum, maximum in ((1, prefill_optimum, max_cache_length), (1, 1, 1)):
        profile = builder.create_optimization_profile()
        for name in ("token_id", "position_id"):
            profile.set_shape(name, (minimum,), (optimum,), (maximum,))
        profile.set_shape("key_positions", (1,), (rows_optimum,), (max_cache_length,))
        builder_config.add_optimization_profile(profile)

    io = {
        "cache_write_indices": cache_write_indices,
        "key_positions": key_positions,
        "masks": _attention_masks(
            net, token_id, cache_write_indices, key_value_lengths, key_positions
        ),
    }
    # One constant in the compute type serves the embedding lookup and the tied LM head.
    tokens_embed = net.weight(weights["transformer.w.weight"])
    position_table = net.constant(positional_encoding(max_cache_length, config.n_embd))
    hidden = net.add(
        net.mul(
            net.cast(network.add_gather(tokens_embed, token_id, 0).get_output(0), trt.float32),
            net.scalar(math.sqrt(config.n_embd), 2),
        ),
        network.add_gather(position_table, position_id, 0).get_output(0),
    )
    presents = []
    for index, layer_caches in enumerate(caches):
        hidden, present_k, present_v = _block(net, config, weights, index, hidden, layer_caches, io)
        presents.append((present_k, present_v))
    hidden = net.layer_norm(
        _last_row(net, hidden, config.n_embd),
        weights["transformer.layernorm.weight"],
        weights["transformer.layernorm.bias"],
        config.layer_norm_epsilon,
    )
    logits = network.add_matrix_multiply(
        net.cast(hidden, net.dtype),
        trt.MatrixOperation.NONE,
        tokens_embed,
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    logits = net.add(net.cast(logits, trt.float32), net.constant(weights["lm_head.bias"], (1, -1)))
    logits.name = "logits"
    network.mark_output(logits)
    for index, (present_k, present_v) in enumerate(presents):
        present_k.name = f"present_k_{index}"
        present_v.name = f"present_v_{index}"
        network.mark_output(present_k)
        network.mark_output(present_v)

    if verbose:
        print(
            f"[trtmc build] ctrl {precision} engine: layers={config.n_layer} "
            f"n_embd={config.n_embd} cache={max_cache_length}",
            file=sys.stderr,
        )
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("CTRL engine build failed")
    return bytes(plan)
