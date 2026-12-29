# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native TensorRT graph for the SegGPT segmentation head.

The patch embedding, the position and token tables and the engine I/O are float32. The
encoder, the feature merge and the decoder run in the work type of the build (float16 in
an fp16 build, float32 otherwise); layer-norm statistics are float32 in both.
"""

import math

import numpy as np
import tensorrt as trt

from . import checkpoint as cfg
from .position import position_embeddings, relative_position


class GraphBuilder:
    """Retain host buffers referenced by TensorRT until serialization."""

    def __init__(self, network: trt.INetworkDefinition) -> None:
        self.network = network
        self._buffers: list[np.ndarray] = []
        # numpy type of new constants and weights; the encoder switches it to the work type.
        self.dtype = np.float32

    def _keep(self, array: np.ndarray) -> trt.Weights:
        contiguous = np.ascontiguousarray(array)
        self._buffers.append(contiguous)
        return trt.Weights(contiguous)

    @staticmethod
    def _check(layer, what: str):
        if layer is None:
            raise RuntimeError(f"TensorRT rejected the SegGPT {what}")
        return layer

    @staticmethod
    def shape(tensor: trt.ITensor) -> tuple[int, ...]:
        return tuple(int(value) for value in tensor.shape)

    def constant(self, values, dtype=None) -> trt.ITensor:
        array = np.ascontiguousarray(np.asarray(values, dtype=dtype or self.dtype))
        layer = self._check(self.network.add_constant(array.shape, self._keep(array)), "constant")
        return layer.get_output(0)

    def scalar(self, value: float, rank: int) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self._check(self.network.add_cast(tensor, dtype), "cast").get_output(0)

    def elementwise(
        self, left: trt.ITensor, right: trt.ITensor, op: trt.ElementWiseOperation
    ) -> trt.ITensor:
        return self._check(
            self.network.add_elementwise(left, right, op), "elementwise operation"
        ).get_output(0)

    def add(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.elementwise(left, right, trt.ElementWiseOperation.SUM)

    def mul(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.elementwise(left, right, trt.ElementWiseOperation.PROD)

    def gelu(self, tensor: trt.ITensor) -> trt.ITensor:
        """Exact GELU matching torch.nn.GELU(approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))."""

        rank = len(self.shape(tensor))
        scaled = self.mul(tensor, self.scalar(float(1.0 / math.sqrt(2.0)), rank))
        erf_out = self._check(
            self.network.add_unary(scaled, trt.UnaryOperation.ERF), "GELU erf"
        ).get_output(0)
        shifted = self.add(erf_out, self.scalar(1.0, rank))
        half = self.mul(tensor, self.scalar(0.5, rank))
        return self.mul(half, shifted)

    def shuffle(
        self,
        tensor: trt.ITensor,
        *,
        first_transpose: tuple[int, ...] | None = None,
        reshape: tuple[int, ...] | None = None,
        second_transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self._check(self.network.add_shuffle(tensor), "shuffle")
        if first_transpose is not None:
            layer.first_transpose = trt.Permutation(first_transpose)
        if reshape is not None:
            layer.reshape_dims = trt.Dims(tuple(int(v) for v in reshape))
        if second_transpose is not None:
            layer.second_transpose = trt.Permutation(second_transpose)
        return layer.get_output(0)

    def slice_static(
        self, tensor: trt.ITensor, start: tuple[int, ...], size: tuple[int, ...]
    ) -> trt.ITensor:
        stride = (1,) * len(start)
        return self._check(
            self.network.add_slice(
                tensor, trt.Dims(tuple(start)), trt.Dims(tuple(size)), trt.Dims(stride)
            ),
            "slice",
        ).get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self._check(self.network.add_concatenation(list(tensors)), "concatenation")
        layer.axis = axis
        return layer.get_output(0)

    def softmax(self, tensor: trt.ITensor, axis: int) -> trt.ITensor:
        layer = self._check(self.network.add_softmax(tensor), "softmax")
        layer.axes = 1 << axis
        return layer.get_output(0)

    def matmul(
        self,
        left: trt.ITensor,
        right: trt.ITensor,
        *,
        transpose_left: bool = False,
        transpose_right: bool = False,
    ) -> trt.ITensor:
        return self._check(
            self.network.add_matrix_multiply(
                left,
                trt.MatrixOperation.TRANSPOSE if transpose_left else trt.MatrixOperation.NONE,
                right,
                trt.MatrixOperation.TRANSPOSE if transpose_right else trt.MatrixOperation.NONE,
            ),
            "matrix multiply",
        ).get_output(0)

    def linear(
        self, tensor: trt.ITensor, weight: np.ndarray, bias: np.ndarray | None = None
    ) -> trt.ITensor:
        rank = len(self.shape(tensor))
        matrix = np.ascontiguousarray(np.asarray(weight, dtype=self.dtype).T)
        if self.shape(tensor)[-1] != matrix.shape[0]:
            raise ValueError(
                f"linear input width {self.shape(tensor)[-1]} does not match weight {matrix.shape}"
            )
        output = self.matmul(
            tensor, self.constant(matrix.reshape((1,) * (rank - 2) + matrix.shape))
        )
        if bias is None:
            return output
        bias_arr = np.asarray(bias, dtype=self.dtype).reshape((1,) * (rank - 1) + (-1,))
        return self.add(output, self.constant(bias_arr))

    def layer_norm(
        self, tensor: trt.ITensor, gamma: np.ndarray, beta: np.ndarray, eps: float
    ) -> trt.ITensor:
        original = tensor.dtype
        tensor = self.cast(tensor, trt.float32)
        rank = len(self.shape(tensor))
        dims = (1,) * (rank - 1) + (self.shape(tensor)[-1],)
        scale = self.constant(np.asarray(gamma).reshape(dims), np.float32)
        bias = self.constant(np.asarray(beta).reshape(dims), np.float32)
        layer = self._check(
            self.network.add_normalization_v2(tensor, scale, bias, 1 << (rank - 1)), "layer norm"
        )
        layer.epsilon = float(eps)
        return self.cast(layer.get_output(0), original)

    def layer_norm_2d(
        self, tensor: trt.ITensor, gamma: np.ndarray, beta: np.ndarray, eps: float
    ) -> trt.ITensor:
        """Channel-wise LayerNorm on an NCHW tensor (SegGPT decoder)."""

        original = tensor.dtype
        tensor = self.cast(tensor, trt.float32)
        channels = self.shape(tensor)[1]
        scale = self.constant(np.asarray(gamma).reshape(1, channels, 1, 1), np.float32)
        bias = self.constant(np.asarray(beta).reshape(1, channels, 1, 1), np.float32)
        layer = self._check(
            self.network.add_normalization_v2(tensor, scale, bias, 1 << 1), "layer norm 2d"
        )
        layer.epsilon = float(eps)
        return self.cast(layer.get_output(0), original)

    def conv2d(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> trt.ITensor:
        weight_arr = np.ascontiguousarray(np.asarray(weight, dtype=self.dtype))
        out_channels, _, kernel_h, kernel_w = weight_arr.shape
        bias_weights = (
            self._keep(np.asarray(bias, dtype=self.dtype)) if bias is not None else trt.Weights()
        )
        layer = self._check(
            self.network.add_convolution_nd(
                tensor,
                int(out_channels),
                (int(kernel_h), int(kernel_w)),
                self._keep(weight_arr),
                bias_weights,
            ),
            "convolution",
        )
        layer.stride_nd = (int(stride), int(stride))
        layer.padding_nd = (int(padding), int(padding))
        layer.num_groups = int(groups)
        return layer.get_output(0)

    def einsum(self, query, table, equation):
        return self._check(
            self.network.add_einsum([query, self.constant(table)], equation),
            "relative position projection",
        ).get_output(0)


def _linear(graph, weights, x, key):
    return graph.linear(x, weights[key + ".weight"], weights[key + ".bias"])


def _norm(graph, weights, x, key):
    return graph.layer_norm(x, weights[key + ".weight"], weights[key + ".bias"], cfg.EPSILON)


def _conv(graph, weights, x, key, **options):
    return graph.conv2d(x, weights[key + ".weight"], weights[key + ".bias"], **options)


def _embed(graph, weights, image_pair, exemplar_mask):
    prefix = "model.embeddings."
    patch_projection = prefix + "patch_embeddings.projection"
    patch_args = {"stride": cfg.PATCH}
    pair = _conv(graph, weights, image_pair, patch_projection, **patch_args)
    exemplar = _conv(graph, weights, exemplar_mask, patch_projection, **patch_args)
    layout = (0, 2, 3, 1)
    pair = graph.shuffle(pair, first_transpose=layout)
    exemplar = graph.shuffle(exemplar, first_transpose=layout)

    height, width = cfg.GRID_HEIGHT, cfg.GRID_WIDTH
    masked_half = graph.constant(
        np.broadcast_to(
            weights[prefix + "mask_token"],
            (1, height // 2, width, cfg.WIDTH),
        )
    )
    exemplar = graph.concat([exemplar, masked_half], axis=1)
    position = graph.constant(
        position_embeddings(
            weights[prefix + "position_embeddings"],
            cfg.PRETRAIN_GRID,
            height,
            width,
        )
    )
    semantic = graph.constant(weights[prefix + "type_token_semantic"])
    streams = []
    for tensor, segment in ((pair, "input"), (exemplar, "prompt")):
        tensor = graph.add(tensor, graph.constant(weights[prefix + "segment_token_" + segment]))
        streams.append(graph.add(graph.add(tensor, position), semantic))
    return graph.concat(streams, axis=0)


def _attention(graph, weights, x, prefix):
    batches, height, width, channels = graph.shape(x)
    heads = cfg.HEADS
    sequence, dim = height * width, channels // heads
    head_groups = batches * heads
    qkv = _linear(graph, weights, x, prefix + "qkv")
    qkv = graph.shuffle(
        qkv, reshape=(batches, sequence, 3, heads, dim), second_transpose=(2, 0, 3, 1, 4)
    )
    query, key, value = [
        graph.shuffle(
            graph.slice_static(qkv, (index, 0, 0, 0, 0), (1, batches, heads, sequence, dim)),
            reshape=(head_groups, sequence, dim),
        )
        for index in range(3)
    ]
    scaled_query = graph.mul(query, graph.scalar(dim**-0.5, 3))
    logits = graph.matmul(scaled_query, key, transpose_right=True)

    query_grid = graph.shuffle(query, reshape=(head_groups, height, width, dim))
    rel_h = graph.einsum(
        query_grid,
        relative_position(weights[prefix + "rel_pos_h"], height),
        "bhwc,hkc->bhwk",
    )
    rel_w = graph.einsum(
        query_grid,
        relative_position(weights[prefix + "rel_pos_w"], width),
        "bhwc,wkc->bhwk",
    )
    logits = graph.shuffle(logits, reshape=(head_groups, height, width, height, width))
    logits = graph.add(
        logits, graph.shuffle(rel_h, reshape=(head_groups, height, width, height, 1))
    )
    logits = graph.add(logits, graph.shuffle(rel_w, reshape=(head_groups, height, width, 1, width)))
    logits = graph.shuffle(logits, reshape=(head_groups, sequence, sequence))
    result = graph.matmul(graph.softmax(logits, 2), value)
    result = graph.shuffle(
        result, reshape=(batches, heads, sequence, dim), second_transpose=(0, 2, 1, 3)
    )
    result = graph.shuffle(result, reshape=(batches, height, width, channels))
    return _linear(graph, weights, result, prefix + "proj")


def _encode(graph, weights, x):
    features = []
    for index in range(cfg.LAYERS):
        prefix = f"model.encoder.layers.{index}."
        normalized = _norm(graph, weights, x, prefix + "layernorm_before")
        x = graph.add(x, _attention(graph, weights, normalized, prefix + "attention."))
        hidden = _norm(graph, weights, x, prefix + "layernorm_after")
        hidden = graph.gelu(_linear(graph, weights, hidden, prefix + "mlp.lin1"))
        x = graph.add(x, _linear(graph, weights, hidden, prefix + "mlp.lin2"))
        if index == cfg.MERGE_INDEX:
            shape = (1, cfg.GRID_HEIGHT, cfg.GRID_WIDTH, cfg.WIDTH)
            first = graph.slice_static(x, (0, 0, 0, 0), shape)
            second = graph.slice_static(x, (1, 0, 0, 0), shape)
            x = graph.mul(graph.add(first, second), graph.scalar(0.5, 4))
        if index in cfg.TAPS:
            features.append(_norm(graph, weights, x, "model.encoder.layernorm"))
    return graph.concat(features, axis=3)


WORK_TYPES = {"fp32": (trt.float32, np.float32), "fp16": (trt.float16, np.float16)}


def build_network(network, weights, precision="fp32"):
    work, work_np = WORK_TYPES[precision]
    graph = GraphBuilder(network)
    pair = network.add_input("image_pair", trt.float32, (1, 3, cfg.CANVAS_HEIGHT, cfg.CANVAS_WIDTH))
    mask = network.add_input(
        "exemplar_mask", trt.float32, (1, 3, cfg.CANVAS_HEIGHT // 2, cfg.CANVAS_WIDTH)
    )
    embedded = _embed(graph, weights, pair, mask)
    graph.dtype = work_np
    x = _encode(graph, weights, graph.cast(embedded, work))
    x = _linear(graph, weights, x, "decoder.decoder_embed")
    x = graph.shuffle(
        x,
        reshape=(1, cfg.GRID_HEIGHT, cfg.GRID_WIDTH, cfg.PATCH, cfg.PATCH, cfg.DECODER_WIDTH),
        second_transpose=(0, 5, 1, 3, 2, 4),
    )
    x = graph.shuffle(x, reshape=(1, cfg.DECODER_WIDTH, cfg.CANVAS_HEIGHT, cfg.CANVAS_WIDTH))
    prefix = "decoder.decoder_pred."
    x = _conv(graph, weights, x, prefix + "conv", padding=1)
    x = graph.layer_norm_2d(
        x,
        weights[prefix + "layernorm.weight"],
        weights[prefix + "layernorm.bias"],
        cfg.EPSILON,
    )
    x = _conv(graph, weights, graph.gelu(x), prefix + "head")
    mask_shape = (1, 3, cfg.CANVAS_HEIGHT // 2, cfg.CANVAS_WIDTH)
    predicted = graph.slice_static(x, (0, 0, cfg.CANVAS_HEIGHT // 2, 0), mask_shape)
    predicted = graph.cast(predicted, trt.float32)
    predicted.name = "predicted_mask"
    network.mark_output(predicted)
    return graph
