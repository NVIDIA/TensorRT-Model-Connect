# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed VidEoMT graph for a single frame, in fp16 or fp32.

The work precision (fp16 by default, or fp32) covers the transformer layers and the mask
and class heads. The patch embedding, the position add and the class and register tokens
are float32, and the hidden state is rounded once at the first layer's input. Layer norms
take their statistics in float32, and the semantic score composition (class softmax, mask
sigmoid and their product) is float32 at every precision.
"""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .config import LAYERNORM2D_EPS, VideomtConfig


class GraphBuilder:
    """Thin TensorRT helper that retains every numpy buffer referenced by `trt.Weights`."""

    def __init__(self, network: trt.INetworkDefinition, work=np.float32) -> None:
        self.network = network
        self.work = np.dtype(work).type
        self.work_trt = {np.float16: trt.float16, np.float32: trt.float32}[self.work]
        self._buffers: list[np.ndarray] = []

    def _keep(self, array: np.ndarray) -> trt.Weights:
        contiguous = np.ascontiguousarray(array)
        self._buffers.append(contiguous)
        return trt.Weights(contiguous)

    @staticmethod
    def _check(layer, what: str):
        if layer is None:
            raise RuntimeError(f"TensorRT rejected the VidEoMT {what}")
        return layer

    @staticmethod
    def shape(tensor: trt.ITensor) -> tuple[int, ...]:
        return tuple(int(value) for value in tensor.shape)

    @staticmethod
    def dtype(tensor: trt.ITensor):
        """The numpy type of ``tensor``, for constants that combine with it."""
        return np.dtype(trt.nptype(tensor.dtype)).type

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self._check(self.network.add_cast(tensor, dtype), "cast").get_output(0)

    def constant(self, values, dtype=np.float32) -> trt.ITensor:
        array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
        layer = self._check(self.network.add_constant(array.shape, self._keep(array)), "constant")
        return layer.get_output(0)

    def scalar(self, value: float, rank: int, dtype=np.float32) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=dtype), dtype=dtype)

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

    def sigmoid(self, tensor: trt.ITensor) -> trt.ITensor:
        return self._check(
            self.network.add_activation(tensor, trt.ActivationType.SIGMOID), "sigmoid"
        ).get_output(0)

    def gelu(self, tensor: trt.ITensor) -> trt.ITensor:
        """Exact GELU matching torch.nn.GELU(approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))."""

        rank = len(self.shape(tensor))
        dtype = self.dtype(tensor)
        scaled = self.mul(tensor, self.scalar(float(1.0 / math.sqrt(2.0)), rank, dtype))
        erf_out = self._check(
            self.network.add_unary(scaled, trt.UnaryOperation.ERF), "GELU erf"
        ).get_output(0)
        shifted = self.add(erf_out, self.scalar(1.0, rank, dtype))
        half = self.mul(tensor, self.scalar(0.5, rank, dtype))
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
        """``tensor @ weight.T + bias`` in the type of ``tensor``."""
        rank = len(self.shape(tensor))
        dtype = self.dtype(tensor)
        matrix = np.ascontiguousarray(np.asarray(weight, dtype=np.float32).T)
        if self.shape(tensor)[-1] != matrix.shape[0]:
            raise ValueError(
                f"linear input width {self.shape(tensor)[-1]} does not match weight {matrix.shape}"
            )
        output = self.matmul(
            tensor,
            self.constant(matrix.reshape((1,) * (rank - 2) + matrix.shape), dtype=dtype),
        )
        if bias is None:
            return output
        bias_arr = np.asarray(bias, dtype=np.float32).reshape((1,) * (rank - 1) + (-1,))
        return self.add(output, self.constant(bias_arr, dtype=dtype))

    def layer_norm(
        self, tensor: trt.ITensor, gamma: np.ndarray, beta: np.ndarray, eps: float
    ) -> trt.ITensor:
        """Layer norm over the last axis; the statistics are float32 at every precision."""
        rank = len(self.shape(tensor))
        dims = (1,) * (rank - 1) + (self.shape(tensor)[-1],)
        scale = self.constant(np.asarray(gamma, dtype=np.float32).reshape(dims))
        bias = self.constant(np.asarray(beta, dtype=np.float32).reshape(dims))
        layer = self._check(
            self.network.add_normalization_v2(
                self.cast(tensor, trt.float32), scale, bias, 1 << (rank - 1)
            ),
            "layer norm",
        )
        layer.epsilon = float(eps)
        return self.cast(layer.get_output(0), tensor.dtype)

    def layer_norm_2d(
        self, tensor: trt.ITensor, gamma: np.ndarray, beta: np.ndarray, eps: float
    ) -> trt.ITensor:
        """Channel-wise LayerNorm on an NCHW tensor (VideomtLayerNorm2d)."""

        channels = self.shape(tensor)[1]
        scale = self.constant(np.asarray(gamma, dtype=np.float32).reshape(1, channels, 1, 1))
        bias = self.constant(np.asarray(beta, dtype=np.float32).reshape(1, channels, 1, 1))
        layer = self._check(
            self.network.add_normalization_v2(self.cast(tensor, trt.float32), scale, bias, 1 << 1),
            "layer norm 2d",
        )
        layer.epsilon = float(eps)
        return self.cast(layer.get_output(0), tensor.dtype)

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
        dtype = self.dtype(tensor)
        weight_arr = np.ascontiguousarray(np.asarray(weight, dtype=dtype))
        out_channels, _, kernel_h, kernel_w = weight_arr.shape
        bias_weights = (
            self._keep(np.asarray(bias, dtype=dtype)) if bias is not None else trt.Weights()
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

    def conv_transpose2d(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
        *,
        stride: int = 2,
    ) -> trt.ITensor:
        dtype = self.dtype(tensor)
        weight_arr = np.ascontiguousarray(np.asarray(weight, dtype=dtype))
        _, out_channels, kernel_h, kernel_w = weight_arr.shape
        bias_weights = (
            self._keep(np.asarray(bias, dtype=dtype)) if bias is not None else trt.Weights()
        )
        layer = self._check(
            self.network.add_deconvolution_nd(
                tensor,
                int(out_channels),
                (int(kernel_h), int(kernel_w)),
                self._keep(weight_arr),
                bias_weights,
            ),
            "deconvolution",
        )
        layer.stride_nd = (int(stride), int(stride))
        return layer.get_output(0)


def _attention(
    g: GraphBuilder,
    hidden_states: trt.ITensor,
    weights: dict[str, np.ndarray],
    prefix: str,
    config: VideomtConfig,
) -> trt.ITensor:
    batch, seq_len, hidden = g.shape(hidden_states)
    heads = config.num_attention_heads
    head_dim = hidden // heads
    scale = float(head_dim**-0.5)

    def split(tensor: trt.ITensor) -> trt.ITensor:
        return g.shuffle(
            tensor, reshape=(batch, seq_len, heads, head_dim), second_transpose=(0, 2, 1, 3)
        )

    q = split(
        g.linear(
            hidden_states, weights[f"{prefix}.q_proj.weight"], weights[f"{prefix}.q_proj.bias"]
        )
    )
    k = split(
        g.linear(
            hidden_states, weights[f"{prefix}.k_proj.weight"], weights[f"{prefix}.k_proj.bias"]
        )
    )
    v = split(
        g.linear(
            hidden_states, weights[f"{prefix}.v_proj.weight"], weights[f"{prefix}.v_proj.bias"]
        )
    )
    scaled_q = g.mul(q, g.scalar(scale, 4, g.dtype(q)))
    scores = g.matmul(scaled_q, k, transpose_right=True)
    probs = g.softmax(scores, axis=3)
    context = g.matmul(probs, v)
    merged = g.shuffle(context, first_transpose=(0, 2, 1, 3), reshape=(batch, seq_len, hidden))
    return g.linear(
        merged, weights[f"{prefix}.out_proj.weight"], weights[f"{prefix}.out_proj.bias"]
    )


def _layer(
    g: GraphBuilder,
    hidden_states: trt.ITensor,
    weights: dict[str, np.ndarray],
    index: int,
    config: VideomtConfig,
) -> trt.ITensor:
    prefix = f"layers.{index}"
    normed = g.layer_norm(
        hidden_states,
        weights[f"{prefix}.norm1.weight"],
        weights[f"{prefix}.norm1.bias"],
        config.layer_norm_eps,
    )
    attn = _attention(g, normed, weights, f"{prefix}.attention", config)
    ls1 = g.constant(
        weights[f"{prefix}.layer_scale1.lambda1"].reshape(1, 1, config.hidden_size), g.work
    )
    hidden_states = g.add(g.mul(attn, ls1), hidden_states)

    normed2 = g.layer_norm(
        hidden_states,
        weights[f"{prefix}.norm2.weight"],
        weights[f"{prefix}.norm2.bias"],
        config.layer_norm_eps,
    )
    mlp = g.linear(normed2, weights[f"{prefix}.mlp.fc1.weight"], weights[f"{prefix}.mlp.fc1.bias"])
    mlp = g.gelu(mlp)
    mlp = g.linear(mlp, weights[f"{prefix}.mlp.fc2.weight"], weights[f"{prefix}.mlp.fc2.bias"])
    ls2 = g.constant(
        weights[f"{prefix}.layer_scale2.lambda1"].reshape(1, 1, config.hidden_size), g.work
    )
    return g.add(g.mul(mlp, ls2), hidden_states)


def _predict(
    g: GraphBuilder,
    norm_hidden_states: trt.ITensor,
    weights: dict[str, np.ndarray],
    config: VideomtConfig,
) -> tuple[trt.ITensor, trt.ITensor]:
    hidden = config.hidden_size
    queries = config.num_queries
    grid = config.grid_size
    mask_size = config.mask_size

    query_tokens = g.slice_static(norm_hidden_states, (0, 0, 0), (1, queries, hidden))
    class_logits = g.linear(
        query_tokens, weights["class_predictor.weight"], weights["class_predictor.bias"]
    )

    patch_start = queries + config.num_prefix_tokens
    patch_tokens = g.slice_static(
        norm_hidden_states, (0, patch_start, 0), (1, config.num_patches, hidden)
    )
    spatial = g.shuffle(patch_tokens, first_transpose=(0, 2, 1), reshape=(1, hidden, grid, grid))

    mask_embed = query_tokens
    for idx in (1, 2):
        mask_embed = g.gelu(
            g.linear(
                mask_embed,
                weights[f"mask_head.fc{idx}.weight"],
                weights[f"mask_head.fc{idx}.bias"],
            )
        )
    mask_embed = g.linear(
        mask_embed, weights["mask_head.fc3.weight"], weights["mask_head.fc3.bias"]
    )

    for block in range(config.num_upscale_blocks):
        prefix = f"upscale_block.block.{block}"
        spatial = g.conv_transpose2d(
            spatial, weights[f"{prefix}.conv1.weight"], weights[f"{prefix}.conv1.bias"], stride=2
        )
        spatial = g.gelu(spatial)
        spatial = g.conv2d(
            spatial, weights[f"{prefix}.conv2.weight"], stride=1, padding=1, groups=hidden
        )
        spatial = g.layer_norm_2d(
            spatial,
            weights[f"{prefix}.layernorm2d.weight"],
            weights[f"{prefix}.layernorm2d.bias"],
            LAYERNORM2D_EPS,
        )

    spatial_flat = g.shuffle(spatial, reshape=(1, hidden, mask_size * mask_size))
    mask_logits = g.matmul(mask_embed, spatial_flat)
    mask_logits = g.shuffle(mask_logits, reshape=(1, queries, mask_size, mask_size))
    return g.cast(mask_logits, trt.float32), g.cast(class_logits, trt.float32)


def build_network(
    network: trt.INetworkDefinition,
    pixels: trt.ITensor,
    weights: dict[str, np.ndarray],
    config: VideomtConfig,
    work=np.float32,
) -> tuple[GraphBuilder, trt.ITensor]:
    """Build the full VidEoMT graph and return `(GraphBuilder, semantic_scores)`.

    ``work`` is the numpy type of the transformer and heads (``np.float16`` or ``np.float32``).
    """

    g = GraphBuilder(network, work)
    hidden = config.hidden_size
    num_patches = config.num_patches
    patch_projection = "embeddings.patch_embeddings.projection"
    patch_proj = g.conv2d(
        pixels,
        weights[f"{patch_projection}.weight"],
        weights[f"{patch_projection}.bias"],
        stride=config.patch_size,
        padding=0,
    )
    patch_tokens = g.shuffle(
        patch_proj, reshape=(1, hidden, num_patches), second_transpose=(0, 2, 1)
    )
    position = g.constant(
        weights["embeddings.position_embeddings.weight"].reshape(1, num_patches, hidden)
    )
    patch_tokens = g.add(patch_tokens, position)

    prefix_parts = [g.constant(weights["embeddings.cls_token"])]
    if config.num_register_tokens > 0:
        prefix_parts.append(g.constant(weights["embeddings.register_tokens"]))
    prefix_parts.append(patch_tokens)
    hidden_states = g.cast(g.concat(prefix_parts, axis=1), g.work_trt)

    query_start_layer = config.num_hidden_layers - config.num_blocks

    for idx in range(config.num_hidden_layers):
        if idx == query_start_layer:
            queries = g.constant(
                weights["query.weight"].reshape(1, config.num_queries, hidden), g.work
            )
            hidden_states = g.concat([queries, hidden_states], axis=1)
        hidden_states = _layer(g, hidden_states, weights, idx, config)

    sequence_output = g.layer_norm(
        hidden_states,
        weights["layernorm.weight"],
        weights["layernorm.bias"],
        config.layer_norm_eps,
    )
    mask_logits, class_logits = _predict(g, sequence_output, weights, config)
    scores = semantic_scores(g, mask_logits, class_logits, config)
    return g, scores


def semantic_scores(g, mask_logits, class_logits, config):
    """Compose scores at the mask grid in FP32; the runtime resizes only afterward."""
    classes = g.slice_static(
        g.softmax(class_logits, axis=2), (0, 0, 0), (1, config.num_queries, config.num_labels)
    )
    grid = config.mask_size
    masks = g.shuffle(g.sigmoid(mask_logits), reshape=(1, config.num_queries, grid * grid))
    scores = g.matmul(classes, masks, transpose_left=True)
    return g.shuffle(scores, reshape=(1, config.num_labels, grid, grid))
