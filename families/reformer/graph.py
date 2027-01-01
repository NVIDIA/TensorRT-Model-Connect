# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly-typed TensorRT graph for ``ReformerModelWithLMHead``.

One engine carries two optimization profiles over the same weights: profile 0
prefills a prefix of up to ``max_cache_length`` tokens in one launch, and profile 1
decodes one token at a time. Tensor contract (``Sq`` = tokens in the launch, ``C`` =
cache capacity):

  inputs   token_id, position_id         int32 [Sq]
           cache_write_indices           int32 [1]   first cache row written
           key_value_lengths             int32 [1]   valid rows after the write
           key_positions                 int32 [R]   0..R-1, valid rows <= R <= C
           cache_k_<i>, cache_v_<i>      float32 [1, num_heads, C, head_dim]
  outputs  logits                        float32 [1, vocab_size], last position only
           present_k_<i>, present_v_<i>  alias cache_k_<i>, cache_v_<i>

Local layers apply exact causal chunk-local masking over
``[max(0, (q_pos // local_attn_chunk_length - local_num_chunks_before) *
local_attn_chunk_length), q_pos]``. LSH layers run up to ``lsh_attn_chunk_length``,
where ``transformers`` executes exact shared-QK causal attention with length-and-dim
key normalization (``eps=1e-6``) and diagonal self-mask ``-1e5``. TF32 is disabled.

Precision: ``fp16`` (the default build) stores the projection weights and the LM head in fp16
and runs those GEMMs in fp16 with fp32 results; ``fp32`` keeps every GEMM in fp32. In both,
the embeddings, layer norms, attention, the two residual streams, the KV cache and the logits
are fp32, so the runtime tensors are the same. The shared query-key projection of the LSH
layers stays an fp32 GEMM in the fp16 build: with it in fp16 (or bf16), TensorRT 11.5 gives
the ``google/reformer-enwik8`` engine wrong LSH attention (teacher-forced KL 0.10 against
``transformers``, where the same rounding in PyTorch changes nothing).

Quantization: ``fp8`` (fp16 build only) runs the projections listed in ``quantization.py`` as
FP8 GEMMs with build-time weight and activation scales; see that module for the recipe.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import tensorrt as trt

from .config import ReformerConfig
from .quantization import QUANTIZATIONS, FP8Context
from .weights import LayerWeights, ReformerWeights

PREFILL_TOKENS_OPTIMUM = 64
ACTIVE_KEY_ROWS_OPTIMUM = 128
_CAUSAL_MASK_VALUE = -1.0e9
_SELF_MASK_VALUE = -1.0e5
_LEN_NORM_EPS = 1.0e-6
PRECISIONS = ("fp16", "fp32")


class _Network:
    """TensorRT graph helpers that pin host weight buffers until serialization.

    ``gemm_dtype`` is the type of the projection GEMMs (fp16 or fp32); every other tensor is fp32.
    ``fp8`` (fp16 GEMMs only) turns the projections it quantizes into FP8 GEMMs.
    """

    def __init__(
        self,
        network: trt.INetworkDefinition,
        gemm_dtype: trt.DataType = trt.float32,
        fp8: FP8Context | None = None,
    ) -> None:
        self.network = network
        self.gemm_dtype = gemm_dtype
        self.fp8 = fp8
        self._arrays: list[np.ndarray] = []

    def constant(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.asarray(values)
        if shape is not None:
            array = array.reshape(shape)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self._arrays.append(array)
        return self.network.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def scalar_f32(self, value: float, rank: int) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def scalar_i32(self, value: int, rank: int) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=np.int32))

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.network.add_elementwise(a, b, op).get_output(0)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def div(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.DIV)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        fp32: bool = False,
    ) -> trt.ITensor:
        """PyTorch ``nn.Linear``: ``tensor @ weight.T (+ bias)`` for ``[out, in]`` weight.

        The GEMM runs in ``gemm_dtype`` unless ``fp32``; the result and the bias add are fp32.
        """
        if fp32 or self.gemm_dtype == trt.float32:
            out = self.network.add_matrix_multiply(
                tensor,
                trt.MatrixOperation.NONE,
                self.constant(weight),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        else:
            activation = self.network.add_cast(tensor, trt.float16).get_output(0)
            if self.fp8 is not None and self.fp8.quantizes(weight):
                out = self.fp8.matmul(self.network, activation, weight)
            else:
                half = self.constant(np.asarray(weight, dtype=np.float16))
                out = self.network.add_matrix_multiply(
                    activation, trt.MatrixOperation.NONE, half, trt.MatrixOperation.TRANSPOSE
                ).get_output(0)
            out = self.network.add_cast(out, trt.float32).get_output(0)
        if bias is not None:
            out = self.add(out, self.constant(bias, (1, -1)))
        return out

    def layer_norm(
        self, tensor: trt.ITensor, weight: np.ndarray, bias: np.ndarray, eps: float
    ) -> trt.ITensor:
        layer = self.network.add_normalization(
            tensor, self.constant(weight, (1, -1)), self.constant(bias, (1, -1)), 1 << 1
        )
        layer.epsilon = eps
        return layer.get_output(0)


def _rows_to_heads(net: _Network, tensor: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    layer = net.network.add_shuffle(tensor)
    layer.reshape_dims = (1, -1, heads, head_dim)
    layer.second_transpose = (0, 2, 1, 3)
    return layer.get_output(0)


def _heads_to_rows(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    layer = net.network.add_shuffle(tensor)
    layer.first_transpose = (0, 2, 1, 3)
    layer.reshape_dims = (-1, width)
    return layer.get_output(0)


def _active_rows(net: _Network, cache: trt.ITensor, key_positions: trt.ITensor) -> trt.ITensor:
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


def _position_embeddings(
    net: _Network, config: ReformerConfig, weights: ReformerWeights, position_id: trt.ITensor
) -> trt.ITensor:
    if not config.axial_pos_embds:
        assert weights.pos_embeddings is not None
        return net.network.add_gather(
            net.constant(weights.pos_embeddings), position_id, 0
        ).get_output(0)
    assert weights.axial_pos_0 is not None and weights.axial_pos_1 is not None
    stride = net.scalar_i32(config.axial_pos_shape[1], 1)
    axis0_idx = net.binary(position_id, stride, trt.ElementWiseOperation.FLOOR_DIV)
    axis1_idx = net.sub(position_id, net.mul(axis0_idx, stride))
    part0 = net.network.add_gather(net.constant(weights.axial_pos_0), axis0_idx, 0).get_output(0)
    part1 = net.network.add_gather(net.constant(weights.axial_pos_1), axis1_idx, 0).get_output(0)
    concat = net.network.add_concatenation([part0, part1])
    concat.axis = 1
    return concat.get_output(0)


def _attention_masks(
    net: _Network,
    config: ReformerConfig,
    token_id: trt.ITensor,
    cache_write_indices: trt.ITensor,
    key_value_lengths: trt.ITensor,
    key_positions: trt.ITensor,
) -> dict[str, trt.ITensor]:
    """Build causal, local-window, non-self, and valid-row boolean masks."""
    network = net.network
    query_count = network.add_shape(token_id).get_output(0)
    query_iota = network.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
    query_iota.set_input(0, query_count)
    query_iota.set_input(1, net.constant(np.array(0, dtype=np.int32)))
    query_iota.set_input(2, net.constant(np.array([1], dtype=np.int32)))

    q_pos_1d = net.add(query_iota.get_output(0), cache_write_indices)
    q_pos = net.reshape(q_pos_1d, (1, 1, -1, 1))
    q_limit = net.add(q_pos, net.scalar_i32(1, 4))
    k_pos = net.reshape(key_positions, (1, 1, 1, -1))
    valid_len = net.reshape(key_value_lengths, (1, 1, 1, 1))

    causal = net.binary(k_pos, q_limit, trt.ElementWiseOperation.LESS)
    valid_key = net.binary(k_pos, valid_len, trt.ElementWiseOperation.LESS)
    causal_valid = net.binary(causal, valid_key, trt.ElementWiseOperation.AND)
    valid_rows = net.binary(
        net.reshape(key_positions, (1, 1, -1, 1)), valid_len, trt.ElementWiseOperation.LESS
    )

    chunk_len = net.scalar_i32(config.local_attn_chunk_length, 4)
    q_chunk = net.binary(q_pos, chunk_len, trt.ElementWiseOperation.FLOOR_DIV)
    start_chunk = net.binary(
        net.sub(q_chunk, net.scalar_i32(config.local_num_chunks_before, 4)),
        net.scalar_i32(0, 4),
        trt.ElementWiseOperation.MAX,
    )
    window_start_minus_1 = net.sub(net.mul(start_chunk, chunk_len), net.scalar_i32(1, 4))
    in_local_window = net.binary(window_start_minus_1, k_pos, trt.ElementWiseOperation.LESS)
    local_mask = net.binary(causal_valid, in_local_window, trt.ElementWiseOperation.AND)

    is_self = net.binary(k_pos, q_pos, trt.ElementWiseOperation.EQUAL)
    not_self = network.add_unary(is_self, trt.UnaryOperation.NOT).get_output(0)

    return {
        "local_mask": local_mask,
        "lsh_causal_mask": causal_valid,
        "lsh_not_self": not_self,
        "valid_rows": valid_rows,
    }


def _len_and_dim_norm(net: _Network, x: trt.ITensor, head_dim: int) -> trt.ITensor:
    """``x / sqrt(mean(x^2, dim=-1) + 1e-6) / sqrt(head_dim)`` in FP32."""
    sq = net.mul(x, x)
    mean_sq = net.network.add_reduce(
        sq, trt.ReduceOperation.AVG, axes=1 << 3, keep_dims=True
    ).get_output(0)
    denom = net.network.add_unary(
        net.add(mean_sq, net.scalar_f32(_LEN_NORM_EPS, 4)), trt.UnaryOperation.SQRT
    ).get_output(0)
    normed = net.div(x, denom)
    return net.div(normed, net.scalar_f32(math.sqrt(head_dim), 4))


def _attend(
    net: _Network,
    kind: str,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    masks: dict[str, trt.ITensor],
) -> trt.ITensor:
    zero = net.scalar_f32(0.0, 4)
    # Zero unused cache rows so uninitialized memory can never produce NaN in matmuls.
    keys = net.network.add_select(masks["valid_rows"], keys, zero).get_output(0)
    values = net.network.add_select(masks["valid_rows"], values, zero).get_output(0)
    scores = net.network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, keys, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    if kind == "local":
        scores = net.network.add_select(
            masks["local_mask"], scores, net.scalar_f32(_CAUSAL_MASK_VALUE, 4)
        ).get_output(0)
    else:
        scores = net.network.add_select(
            masks["lsh_causal_mask"], scores, net.scalar_f32(_CAUSAL_MASK_VALUE, 4)
        ).get_output(0)
        scores = net.network.add_select(
            masks["lsh_not_self"], scores, net.scalar_f32(_SELF_MASK_VALUE, 4)
        ).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 3
    return net.network.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, values, trt.MatrixOperation.NONE
    ).get_output(0)


def _reversible_block(
    net: _Network,
    config: ReformerConfig,
    layer: LayerWeights,
    attn_output: trt.ITensor,
    hidden_states: trt.ITensor,
    caches: tuple[trt.ITensor, trt.ITensor],
    io: dict,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor, trt.ITensor]:
    heads, head_dim, all_heads = (
        config.num_attention_heads,
        config.attention_head_size,
        config.all_head_size,
    )
    normed = net.layer_norm(
        hidden_states, layer.attn_ln_weight, layer.attn_ln_bias, config.layer_norm_eps
    )
    value = _rows_to_heads(net, net.linear(normed, layer.value_weight), heads, head_dim)
    if layer.kind == "local":
        assert layer.query_weight is not None and layer.key_weight is not None
        query = _rows_to_heads(net, net.linear(normed, layer.query_weight), heads, head_dim)
        key = _rows_to_heads(net, net.linear(normed, layer.key_weight), heads, head_dim)
        key = net.div(key, net.scalar_f32(math.sqrt(head_dim), 4))
    else:
        assert layer.query_key_weight is not None
        # fp32 in every build: TensorRT 11.5 computes wrong LSH attention from an fp16 query-key.
        qk = _rows_to_heads(
            net, net.linear(normed, layer.query_key_weight, fp32=True), heads, head_dim
        )
        query = qk
        key = _len_and_dim_norm(net, qk, head_dim)

    updates = []
    for cache, rows in zip(caches, (key, value)):
        update = net.network.add_kv_cache_update(
            cache, rows, io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not create the Reformer KV-cache update")
        updates.append(update.get_output(0))
    active_k = _active_rows(net, updates[0], io["key_positions"])
    active_v = _active_rows(net, updates[1], io["key_positions"])
    context = _attend(net, layer.kind, query, active_k, active_v, io["masks"])
    attn_delta = net.linear(_heads_to_rows(net, context, all_heads), layer.attn_out_weight)
    attn_output = net.add(attn_output, attn_delta)

    ff_norm = net.layer_norm(
        attn_output, layer.ff_ln_weight, layer.ff_ln_bias, config.layer_norm_eps
    )
    ff_inner = net.network.add_activation(
        net.linear(ff_norm, layer.ff_dense_weight, layer.ff_dense_bias), trt.ActivationType.RELU
    ).get_output(0)
    ff_delta = net.linear(ff_inner, layer.ff_out_weight, layer.ff_out_bias)
    hidden_states = net.add(hidden_states, ff_delta)
    return attn_output, hidden_states, updates[0], updates[1]


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.sub(shape, net.constant(np.array([1, width], dtype=np.int64)))
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def build_engine(
    config: ReformerConfig,
    weights: ReformerWeights,
    *,
    max_cache_length: int,
    verbose: bool,
    precision: str = "fp32",
    quantization: str | None = None,
) -> bytes:
    """Serialize the prefill/decode engine for a cache of ``max_cache_length`` rows."""
    if precision not in PRECISIONS:
        raise ValueError(f"Reformer precision must be one of {PRECISIONS}, got {precision!r}")
    if quantization is not None and quantization not in QUANTIZATIONS:
        raise ValueError(
            f"Reformer quantization must be one of {QUANTIZATIONS}, got {quantization!r}"
        )
    if quantization == "fp8" and precision != "fp16":
        raise ValueError("Reformer quantization fp8 requires precision fp16")
    max_allowed = config.max_supported_sequence_length
    if not 1 <= max_cache_length <= max_allowed:
        raise ValueError(f"Reformer max_cache_length must be in [1, {max_allowed}]")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    fp8 = None
    if quantization == "fp8":
        fp8 = FP8Context.calibrate(config, weights)
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    net = _Network(network, trt.float16 if precision == "fp16" else trt.float32, fp8)

    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    cache_write_indices = network.add_input("cache_write_indices", trt.int32, (1,))
    key_value_lengths = network.add_input("key_value_lengths", trt.int32, (1,))
    key_positions = network.add_input("key_positions", trt.int32, (-1,))
    cache_shape = (1, config.num_attention_heads, max_cache_length, config.attention_head_size)
    caches = [
        (
            network.add_input(f"cache_k_{index}", trt.float32, cache_shape),
            network.add_input(f"cache_v_{index}", trt.float32, cache_shape),
        )
        for index in range(config.num_hidden_layers)
    ]

    prefill_opt = min(PREFILL_TOKENS_OPTIMUM, max_cache_length)
    rows_opt = min(ACTIVE_KEY_ROWS_OPTIMUM, max_cache_length)
    for minimum, optimum, maximum in ((1, prefill_opt, max_cache_length), (1, 1, 1)):
        profile = builder.create_optimization_profile()
        for name in ("token_id", "position_id"):
            profile.set_shape(name, (minimum,), (optimum,), (maximum,))
        profile.set_shape("key_positions", (1,), (rows_opt,), (max_cache_length,))
        builder_config.add_optimization_profile(profile)

    io = {
        "cache_write_indices": cache_write_indices,
        "key_positions": key_positions,
        "masks": _attention_masks(
            net, config, token_id, cache_write_indices, key_value_lengths, key_positions
        ),
    }

    word_emb = network.add_gather(
        net.constant(weights.word_embeddings), token_id, 0
    ).get_output(0)
    pos_emb = _position_embeddings(net, config, weights, position_id)
    embeddings = net.add(word_emb, pos_emb)

    attn_output = embeddings
    hidden_states = embeddings
    presents = []
    for layer, layer_caches in zip(weights.layers, caches):
        attn_output, hidden_states, present_k, present_v = _reversible_block(
            net, config, layer, attn_output, hidden_states, layer_caches, io
        )
        presents.append((present_k, present_v))

    concat = network.add_concatenation([attn_output, hidden_states])
    concat.axis = 1
    last_hidden = _last_row(net, concat.get_output(0), 2 * config.hidden_size)
    final_normed = net.layer_norm(
        last_hidden, weights.final_ln_weight, weights.final_ln_bias, config.layer_norm_eps
    )
    logits = net.linear(final_normed, weights.lm_head_weight)
    logits.name = "logits"
    network.mark_output(logits)

    for index, (present_k, present_v) in enumerate(presents):
        present_k.name = f"present_k_{index}"
        present_v.name = f"present_v_{index}"
        network.mark_output(present_k)
        network.mark_output(present_v)

    if verbose:
        print(
            f"[trtmc build] reformer {precision} {quantization or 'unquantized'} engine: "
            f"layers={config.num_hidden_layers} "
            f"hidden={config.hidden_size} cache={max_cache_length}",
            file=sys.stderr,
        )
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("Reformer engine build failed")
    return bytes(plan)
