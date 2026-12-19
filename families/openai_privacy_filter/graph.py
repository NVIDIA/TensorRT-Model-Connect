# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT graph of the privacy-filter token classifier.

One request is one sequence of ``T`` token ids (``input_ids [T]``, dynamic) and
yields float32 ``logits [T, labels]``. Per layer:

* RMSNorm, then Q/K/V projections with bias; interleaved-pair rotary
  embedding from host tables (YaRN gain included); Q and K each scaled by
  ``head_dim ** -0.25``.
* Grouped-query attention over the bidirectional band ``|i - j| <= window``,
  computed in blocks of ``window`` queries against their three neighbouring key
  blocks. Each head appends its sink logit as one extra softmax column, which
  is then dropped.
* RMSNorm, router logits with bias, top-k over the raw logits and a softmax over
  the selected values. Every expert is evaluated with one GEMM; its clamped
  SwiGLU output ``(up + 1) * gate * sigmoid(alpha * gate)`` goes through the
  per-expert down projection, and each token's selected outputs are gathered
  and summed with the routing weights.

The reference divides the routing weights by ``k`` and multiplies the expert
sum by ``k``; both are exact powers-of-two rescalings, so the graph omits them.

``dtype`` is the type of the projection, expert and attention GEMMs (float32,
float16 or bfloat16). The residual stream, RMSNorm, rotary embedding, router,
top-k, attention softmax and ``score`` head are float32 in every precision, so
the expert choice uses float32 router logits as in the reference.

``quant`` (a ``quantization.QuantContext``) makes the expert gate/up GEMM of the
listed layers FP8 (``quantization="fp8"``).
"""

from __future__ import annotations

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import ModelConfig
from .weights import LayerWeights, ModelWeights

INPUT_NAME = "input_ids"
OUTPUT_NAME = "logits"

_NUMPY_TYPES = {
    trt.float32: np.float32,
    trt.float16: np.float16,
    trt.bfloat16: ml_dtypes.bfloat16,
}


class _Graph:
    """Small builder over one strongly typed network; keeps every constant alive."""

    def __init__(
        self, network: trt.INetworkDefinition, dtype: trt.DataType = trt.float32, quant=None
    ):
        if dtype not in _NUMPY_TYPES:
            raise ValueError(f"unsupported GEMM dtype {dtype}")
        self.network = network
        self.dtype = dtype
        self.quant = quant
        self._arrays: list[np.ndarray] = []

    def constant(
        self, values: np.ndarray, shape: tuple[int, ...] | None = None, dtype=None
    ) -> trt.ITensor:
        """Constant in ``dtype`` (a TensorRT type; default: the dtype of ``values``)."""
        if dtype is not None:
            values = np.asarray(values).astype(_NUMPY_TYPES[dtype])
        array = np.ascontiguousarray(values)
        self._arrays.append(array)
        if array.dtype == np.dtype(ml_dtypes.bfloat16):
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        elif array.dtype in (np.float32, np.float16, np.int32, np.int64):
            weights = trt.Weights(array)
        else:
            raise TypeError(f"unsupported constant dtype {array.dtype}")
        return self.network.add_constant(tuple(shape or array.shape), weights).get_output(0)

    def weight(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        """GEMM operand in the graph's GEMM dtype."""
        return self.constant(values, shape, self.dtype)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def scalar(self, value: float, rank: int, dtype=trt.float32) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), dtype=dtype)

    def shape_of(self, *parts) -> trt.ITensor:
        """Concatenate int64 shape pieces: ints become constants, tensors are used as given."""
        tensors = [
            self.constant(np.array([part], dtype=np.int64)) if isinstance(part, int) else part
            for part in parts
        ]
        layer = self.network.add_concatenation(tensors)
        layer.axis = 0
        return layer.get_output(0)

    def elementwise(self, left, right, op) -> trt.ITensor:
        return self.network.add_elementwise(left, right, op).get_output(0)

    def add(self, left, right):
        return self.elementwise(left, right, trt.ElementWiseOperation.SUM)

    def sub(self, left, right):
        return self.elementwise(left, right, trt.ElementWiseOperation.SUB)

    def mul(self, left, right):
        return self.elementwise(left, right, trt.ElementWiseOperation.PROD)

    def reshape(self, tensor, dims, first=None, second=None) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        if first is not None:
            layer.first_transpose = first
        if dims is not None:
            layer.reshape_dims = dims
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def slice(self, tensor, start, shape: trt.ITensor, stride, fill: bool = False) -> trt.ITensor:
        layer = self.network.add_slice(tensor, start, (1,) * len(start), stride)
        layer.set_input(2, shape)
        if fill:
            layer.mode = trt.SampleMode.FILL
        return layer.get_output(0)

    def matmul(self, left, right, transpose_right: bool = False) -> trt.ITensor:
        return self.network.add_matrix_multiply(
            left,
            trt.MatrixOperation.NONE,
            right,
            trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE,
        ).get_output(0)

    def linear(self, tensor, weight: np.ndarray, bias: np.ndarray, dtype=None) -> trt.ITensor:
        """``tensor @ weight + bias`` in ``dtype`` (default: the GEMM dtype)."""
        dtype = dtype or self.dtype
        product = self.matmul(self.cast(tensor, dtype), self.constant(weight, dtype=dtype))
        return self.add(product, self.constant(bias, (1, bias.shape[0]), dtype))

    def rms_norm(self, tensor, weight: np.ndarray, eps: float) -> trt.ITensor:
        mean = self.network.add_reduce(
            self.mul(tensor, tensor), trt.ReduceOperation.AVG, 1 << 1, True
        ).get_output(0)
        root = self.network.add_unary(self.add(mean, self.scalar(eps, 2)), trt.UnaryOperation.SQRT)
        inverse = self.network.add_unary(root.get_output(0), trt.UnaryOperation.RECIP).get_output(0)
        return self.mul(self.mul(tensor, inverse), self.constant(weight, (1, weight.shape[0])))


def _rotate(graph: _Graph, tensor, heads: int, length, cos, sin, half: int) -> trt.ITensor:
    """Interleaved-pair rotary embedding of ``tensor [heads, T, 2 * half]``."""
    shape = graph.shape_of(heads, length, half)
    even = graph.slice(tensor, (0, 0, 0), shape, (1, 1, 2))
    odd = graph.slice(tensor, (0, 0, 1), shape, (1, 1, 2))
    first = graph.sub(graph.mul(even, cos), graph.mul(odd, sin))
    second = graph.add(graph.mul(odd, cos), graph.mul(even, sin))
    pair = graph.network.add_concatenation(
        [graph.reshape(first, (0, 0, 0, 1)), graph.reshape(second, (0, 0, 0, 1))]
    )
    pair.axis = 3
    return graph.reshape(pair.get_output(0), (0, 0, 2 * half))


class _BandMask:
    """Additive mask ``[1, 1, blocks, window, 3 * window]`` of the block-local attention.

    Query ``i = b * window + r`` of block ``b`` sees key ``j = (b - 1) * window + c``
    of its three neighbouring key blocks when ``|i - j| <= window`` (``r <= c <=
    r + 2 * window``) and ``0 <= j < T``.
    """

    def __init__(self, graph: _Graph, config: ModelConfig, length, max_length: int):
        window = config.sliding_window
        self.window = graph.constant(np.array([window], dtype=np.int64))
        self.blocks = graph.elementwise(
            graph.add(length, graph.constant(np.array([window - 1], dtype=np.int64))),
            self.window,
            trt.ElementWiseOperation.FLOOR_DIV,
        )  # int64 [1]: ceil(T / window)
        self.padded = graph.mul(self.blocks, self.window)
        rows = np.arange(window)[:, None]
        columns = np.arange(3 * window)[None, :]
        band = (columns >= rows) & (columns <= rows + 2 * window)
        max_blocks = -(-max_length // window)
        keys = graph.constant(np.arange(-window, (max_blocks + 1) * window, dtype=np.int32))
        keys = graph.reshape(graph.slice(keys, (0,), self.outer(graph), (1,)), (-1, window))
        keys = graph.reshape(
            self.neighbours(graph, keys, (window,)), (-1, 1, 3 * window)
        )  # [blocks, 1, 3 * window]
        count = graph.reshape(graph.cast(length, trt.int32), (1, 1, 1))
        inside = graph.elementwise(
            graph.elementwise(keys, count, trt.ElementWiseOperation.LESS),
            graph.elementwise(
                keys,
                graph.constant(np.full((1, 1, 1), -1, dtype=np.int32)),
                trt.ElementWiseOperation.GREATER,
            ),
            trt.ElementWiseOperation.AND,
        )
        inside = graph.elementwise(
            inside,
            graph.elementwise(
                graph.constant(band.reshape(1, window, 3 * window).astype(np.int32)),
                graph.constant(np.ones((1, 1, 1), dtype=np.int32)),
                trt.ElementWiseOperation.EQUAL,
            ),
            trt.ElementWiseOperation.AND,
        )  # [blocks, window, 3 * window]
        additive = graph.network.add_select(
            inside, graph.scalar(0.0, 3), graph.scalar(float(np.finfo(np.float32).min), 3)
        ).get_output(0)
        self.additive = graph.reshape(additive, (1, 1, -1, window, 3 * window))

    def outer(self, graph: _Graph) -> trt.ITensor:
        """``(blocks + 2) * window``: the padded length with one zero block on each side."""
        return graph.add(
            self.padded, graph.mul(self.window, graph.constant(np.array([2], np.int64)))
        )

    def neighbours(self, graph: _Graph, tensor, inner: tuple[int, ...]) -> trt.ITensor:
        """``tensor [..., blocks + 2, *inner]`` -> ``[..., blocks, 3 * inner[0], *inner[1:]]``:
        each block's previous, own and next block side by side."""
        lead = len(tensor.shape) - len(inner) - 1
        leading = tuple(tensor.shape[:lead])
        shape = graph.shape_of(*leading, self.blocks, *inner)
        rank = len(tensor.shape)
        joined = graph.network.add_concatenation(
            [
                graph.slice(tensor, (0,) * lead + (start,) + (0,) * len(inner), shape, (1,) * rank)
                for start in range(3)
            ]
        )
        joined.axis = lead + 1
        return joined.get_output(0)


def _banded_attention(graph, config, layer, query, key, value, length, mask) -> trt.ITensor:
    """Grouped-query attention of ``query [heads, T, d]`` over ``key``/``value [kv, T, d]``.

    The queries are split into blocks of ``window``. Every key within
    ``|i - j| <= window`` of a block lies in the block before, the block itself
    or the block after, so each query scores ``3 * window`` keys instead of ``T``.
    Scores, sinks and the softmax are float32. Returns ``[heads, T, d]``.
    """
    heads, kv_heads, head_dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    group = heads // kv_heads
    window = config.sliding_window
    unit = (1, 1, 1)
    query = graph.slice(
        query, (0, 0, 0), graph.shape_of(heads, mask.padded, head_dim), unit, fill=True
    )
    query = graph.reshape(query, (kv_heads, group, -1, window, head_dim))

    def windows(tensor):
        # [kv, T, d] -> [kv, 1, blocks, 3 * window, d], zero rows outside the sequence.
        tensor = graph.slice(
            tensor,
            (0, -window, 0),
            graph.shape_of(kv_heads, mask.outer(graph), head_dim),
            unit,
            fill=True,
        )
        tensor = graph.reshape(tensor, (kv_heads, -1, window, head_dim))
        tensor = mask.neighbours(graph, tensor, (window, head_dim))
        return graph.reshape(tensor, (kv_heads, 1, -1, 3 * window, head_dim))

    scores = graph.cast(graph.matmul(query, windows(key), transpose_right=True), trt.float32)
    scores = graph.add(scores, mask.additive)  # [kv, group, blocks, window, 3 * window]
    # One sink logit per head as an extra softmax column, dropped after the softmax.
    column_shape = graph.shape_of(kv_heads, group, mask.blocks, window, 1)
    column = graph.slice(scores, (0,) * 5, column_shape, (1,) * 5)
    sinks = graph.add(
        graph.mul(column, graph.scalar(0.0, 5)),
        graph.constant(layer.sinks, (kv_heads, group, 1, 1, 1)),
    )
    joined = graph.network.add_concatenation([scores, sinks])
    joined.axis = 4
    softmax = graph.network.add_softmax(joined.get_output(0))
    softmax.axes = 1 << 4
    probs = graph.slice(
        softmax.get_output(0),
        (0,) * 5,
        graph.shape_of(kv_heads, group, mask.blocks, window, 3 * window),
        (1,) * 5,
    )
    context = graph.matmul(graph.cast(probs, graph.dtype), windows(value))
    context = graph.reshape(context, (heads, -1, head_dim))  # [heads, blocks * window, d]
    return graph.slice(context, (0, 0, 0), graph.shape_of(heads, length, head_dim), unit)


def _attention(
    graph: _Graph, config: ModelConfig, layer: LayerWeights, hidden, length, cos, sin, mask
) -> trt.ITensor:
    heads, kv_heads, head_dim = (
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
    )
    scale = graph.scalar(float(np.float32(head_dim**-0.25)), 3)

    def project(weight, bias, count):
        rows = graph.linear(hidden, weight, bias)  # [T, count * head_dim]
        return graph.reshape(rows, (0, count, head_dim), second=(1, 0, 2))  # [count, T, head_dim]

    def rotated(weight, bias, count):
        tensor = graph.cast(project(weight, bias, count), trt.float32)
        tensor = graph.mul(_rotate(graph, tensor, count, length, cos, sin, head_dim // 2), scale)
        return graph.cast(tensor, graph.dtype)

    query = rotated(layer.q_weight, layer.q_bias, heads)
    key = rotated(layer.k_weight, layer.k_bias, kv_heads)
    value = project(layer.v_weight, layer.v_bias, kv_heads)
    context = _banded_attention(graph, config, layer, query, key, value, length, mask)
    context = graph.reshape(context, (0, heads * head_dim), first=(1, 0, 2))  # [T, heads * d]
    return graph.cast(graph.linear(context, layer.o_weight, layer.o_bias), trt.float32)


def _routing(graph: _Graph, config: ModelConfig, layer: LayerWeights, hidden):
    """Float32 router: ``(indices [T, k] int32, weights [T, k] float32)``."""
    router = graph.linear(hidden, layer.router_weight, layer.router_bias, trt.float32)
    top = graph.network.add_topk(router, trt.TopKOperation.MAX, config.num_experts_per_tok, 1 << 1)
    routing = graph.network.add_softmax(top.get_output(0))
    routing.axes = 1 << 1
    return top.get_output(1), routing.get_output(0)


def _swiglu(graph: _Graph, config: ModelConfig, gate_up, length) -> trt.ITensor:
    experts, inner = config.num_local_experts, config.intermediate_size
    half = graph.shape_of(length, experts, inner)
    gate = graph.slice(gate_up, (0, 0, 0), half, (1, 1, 1))
    linear = graph.slice(gate_up, (0, 0, inner), half, (1, 1, 1))
    dtype = gate_up.dtype
    limit = graph.scalar(config.swiglu_limit, 3, dtype)
    gate = graph.elementwise(gate, limit, trt.ElementWiseOperation.MIN)
    linear = graph.elementwise(
        graph.elementwise(linear, limit, trt.ElementWiseOperation.MIN),
        graph.scalar(-config.swiglu_limit, 3, dtype),
        trt.ElementWiseOperation.MAX,
    )
    sigmoid = graph.network.add_activation(
        graph.mul(gate, graph.scalar(config.swiglu_alpha, 3, dtype)), trt.ActivationType.SIGMOID
    )
    return graph.mul(
        graph.add(linear, graph.scalar(1.0, 3, dtype)), graph.mul(gate, sigmoid.get_output(0))
    )  # [T, experts, inner]


def _experts(graph, config, layer, hidden, length, index: int) -> trt.ITensor:
    """Every expert in one GEMM, then a gather of each token's selected outputs.

    Evaluating all experts costs ``num_local_experts / num_experts_per_tok`` times
    the routed work but needs no token sorting.
    """
    experts, top_k, width = (
        config.num_local_experts,
        config.num_experts_per_tok,
        config.hidden_size,
    )
    inner = config.intermediate_size
    indices, routing = _routing(graph, config, layer, hidden)
    name = f"layer.{index}.expert_gate_up"
    if graph.quant is not None and graph.quant.quantized(name):
        gate_up = graph.quant.matmul(
            graph.network, graph.cast(hidden, graph.dtype), layer.gate_up_weight, name, graph.dtype
        )
    else:
        gate_up = graph.matmul(graph.cast(hidden, graph.dtype), graph.weight(layer.gate_up_weight))
    gate_up = graph.add(
        graph.reshape(gate_up, (0, experts, 2 * inner)),
        graph.weight(layer.gate_up_bias, (1, experts, 2 * inner)),
    )
    activated = _swiglu(graph, config, gate_up, length)
    per_expert = graph.reshape(activated, None, first=(1, 0, 2))  # [experts, T, inner]
    down = graph.matmul(per_expert, graph.weight(layer.down_weight))
    down = graph.add(down, graph.weight(layer.down_bias, (experts, 1, width)))
    by_token = graph.reshape(down, None, first=(1, 0, 2))  # [T, experts, hidden]
    gather = graph.network.add_gather_v2(
        by_token, graph.reshape(indices, (0, top_k, 1)), trt.GatherMode.ND
    )
    gather.num_elementwise_dims = 1
    selected = graph.cast(gather.get_output(0), trt.float32)
    weighted = graph.mul(selected, graph.reshape(routing, (0, top_k, 1)))  # [T, top_k, hidden]
    return graph.network.add_reduce(weighted, trt.ReduceOperation.SUM, 1 << 1, False).get_output(0)


def build_network(
    network: trt.INetworkDefinition,
    config: ModelConfig,
    weights: ModelWeights,
    max_length: int,
    dtype: trt.DataType = trt.float32,
    quant=None,
) -> _Graph:
    """Populate ``network``; the returned builder owns the constant arrays until serialization."""
    graph = _Graph(network, dtype, quant)
    input_ids = network.add_input(INPUT_NAME, trt.int32, (-1,))
    length = network.add_shape(input_ids).get_output(0)  # int64 [1]
    hidden = graph.cast(
        network.add_gather(graph.weight(weights.embedding), input_ids, 0).get_output(0),
        trt.float32,
    )  # [T, hidden]

    half = config.head_dim // 2
    cos_table, sin_table = config.rope.tables(config.head_dim, max_length)
    table_shape = graph.shape_of(length, half)
    cos = graph.reshape(
        graph.slice(graph.constant(cos_table), (0, 0), table_shape, (1, 1)), (1, -1, half)
    )
    sin = graph.reshape(
        graph.slice(graph.constant(sin_table), (0, 0), table_shape, (1, 1)), (1, -1, half)
    )
    mask = _BandMask(graph, config, length, max_length)

    for index, layer in enumerate(weights.layers):
        normed = graph.rms_norm(hidden, layer.input_norm, config.rms_norm_eps)
        hidden = graph.add(hidden, _attention(graph, config, layer, normed, length, cos, sin, mask))
        normed = graph.rms_norm(hidden, layer.post_attention_norm, config.rms_norm_eps)
        hidden = graph.add(hidden, _experts(graph, config, layer, normed, length, index))
    hidden = graph.rms_norm(hidden, weights.final_norm, config.rms_norm_eps)
    logits = graph.linear(hidden, weights.score_weight, weights.score_bias, trt.float32)
    logits.name = OUTPUT_NAME
    network.mark_output(logits)
    return graph
