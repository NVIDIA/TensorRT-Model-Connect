# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graph for EoMT and EoMT-DINOv3, in fp16 or fp32.

Builds the full ViT backbone, late query injection, optional deterministic masked attention on the
final `num_blocks` layers, transposed-convolution upscale blocks, mask/class heads, and the
semantic score map (`einsum("bqc, bqhw -> bchw", softmax(class_logits)[..., :-1], sigmoid(up_masks))`).

The work type (fp16 by default) covers the matmuls, GELU and softmax of the transformer layers,
the mask and class heads and the upscale blocks. These stay float32 at every precision: the patch
embedding, the position add, the class, register and query tokens, the residual stream between
layers, layer-norm statistics, the attention mask and the semantic score composition (class
softmax, mask upsampling and sigmoid and their product). The DINOv3 backbone has massive
activations: its residual stream reaches about 1.5e5 and the first MLP output about 5e4, close to
the fp16 limit of 65504. So the fp16 MLP output projection runs with its weight and bias divided by
`MLP_OUTPUT_SHRINK`, and its output is scaled back in float32 together with LayerScale.
"""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .config import LAYERNORM2D_EPS, EomtConfig
from .rope import rotary_tables


# numpy storage type of the constants of each TensorRT type the graph uses.
_NUMPY_TYPES = {trt.float32: np.float32, trt.float16: np.float16}
# Divisor of the fp16 MLP output projection (a power of two, so the division is exact): keeps the
# DINOv3 first-layer MLP output (about 5e4 before LayerScale) well inside the fp16 range.
MLP_OUTPUT_SHRINK = 16.0


class GraphBuilder:
    """Thin TensorRT helper that retains every numpy buffer referenced by `trt.Weights`."""

    def __init__(self, network: trt.INetworkDefinition, work: trt.DataType = trt.float32) -> None:
        if work not in _NUMPY_TYPES:
            raise ValueError(f"EoMT builds fp32 or fp16 work, got {work}")
        self.network = network
        self.work = work
        self._buffers: list[np.ndarray] = []

    def _keep(self, array: np.ndarray, dtype: trt.DataType = trt.float32) -> trt.Weights:
        """``array`` as ``trt.Weights`` of ``dtype``; the buffer lives as long as the builder."""
        contiguous = np.ascontiguousarray(np.asarray(array, dtype=_NUMPY_TYPES[dtype]))
        self._buffers.append(contiguous)
        return trt.Weights(contiguous)

    @staticmethod
    def _check(layer, what: str):
        if layer is None:
            raise RuntimeError(f"TensorRT rejected the EoMT {what}")
        return layer

    @staticmethod
    def shape(tensor: trt.ITensor) -> tuple[int, ...]:
        return tuple(int(value) for value in tensor.shape)

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self._check(self.network.add_cast(tensor, dtype), "cast").get_output(0)

    def constant(self, values, dtype: trt.DataType = trt.float32) -> trt.ITensor:
        array = np.asarray(values, dtype=np.float32)
        layer = self._check(
            self.network.add_constant(array.shape, self._keep(array, dtype)), "constant"
        )
        return layer.get_output(0)

    def scalar(self, value: float, rank: int, dtype: trt.DataType = trt.float32) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), dtype)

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

    def greater(self, left: trt.ITensor, right: trt.ITensor) -> trt.ITensor:
        return self.elementwise(left, right, trt.ElementWiseOperation.GREATER)

    def select(
        self, condition: trt.ITensor, then_tensor: trt.ITensor, else_tensor: trt.ITensor
    ) -> trt.ITensor:
        return self._check(
            self.network.add_select(condition, then_tensor, else_tensor), "select"
        ).get_output(0)

    def sigmoid(self, tensor: trt.ITensor) -> trt.ITensor:
        return self._check(
            self.network.add_activation(tensor, trt.ActivationType.SIGMOID), "sigmoid"
        ).get_output(0)

    def gelu(self, tensor: trt.ITensor) -> trt.ITensor:
        """Exact GELU matching torch.nn.GELU(approximate='none'): 0.5 * x * (1 + erf(x / sqrt(2)))."""

        rank = len(self.shape(tensor))
        dtype = tensor.dtype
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
        dtype = tensor.dtype
        matrix = np.ascontiguousarray(np.asarray(weight, dtype=np.float32).T)
        if self.shape(tensor)[-1] != matrix.shape[0]:
            raise ValueError(
                f"linear input width {self.shape(tensor)[-1]} does not match weight {matrix.shape}"
            )
        output = self.matmul(
            tensor, self.constant(matrix.reshape((1,) * (rank - 2) + matrix.shape), dtype)
        )
        if bias is None:
            return output
        bias_arr = np.asarray(bias, dtype=np.float32).reshape((1,) * (rank - 1) + (-1,))
        return self.add(output, self.constant(bias_arr, dtype))

    def layer_norm(
        self, tensor: trt.ITensor, gamma: np.ndarray, beta: np.ndarray, eps: float
    ) -> trt.ITensor:
        """Layer norm over the last axis with float32 statistics; the output has the work type."""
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
        return self.cast(layer.get_output(0), self.work)

    def layer_norm_2d(
        self, tensor: trt.ITensor, gamma: np.ndarray, beta: np.ndarray, eps: float
    ) -> trt.ITensor:
        """Channel-wise LayerNorm on an NCHW tensor (EomtLayerNorm2d)."""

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
        dtype = tensor.dtype
        weight_arr = np.asarray(weight, dtype=np.float32)
        out_channels, _, kernel_h, kernel_w = weight_arr.shape
        bias_weights = self._keep(bias, dtype) if bias is not None else trt.Weights()
        layer = self._check(
            self.network.add_convolution_nd(
                tensor,
                int(out_channels),
                (int(kernel_h), int(kernel_w)),
                self._keep(weight_arr, dtype),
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
        dtype = tensor.dtype
        weight_arr = np.asarray(weight, dtype=np.float32)
        _, out_channels, kernel_h, kernel_w = weight_arr.shape
        bias_weights = self._keep(bias, dtype) if bias is not None else trt.Weights()
        layer = self._check(
            self.network.add_deconvolution_nd(
                tensor,
                int(out_channels),
                (int(kernel_h), int(kernel_w)),
                self._keep(weight_arr, dtype),
                bias_weights,
            ),
            "deconvolution",
        )
        layer.stride_nd = (int(stride), int(stride))
        return layer.get_output(0)

    def resize_bilinear(self, tensor: trt.ITensor, height: int, width: int) -> trt.ITensor:
        """torch.nn.functional.interpolate(mode='bilinear', align_corners=False)."""

        dims = self.shape(tensor)
        layer = self._check(self.network.add_resize(tensor), "resize")
        layer.shape = dims[:-2] + (int(height), int(width))
        layer.resize_mode = trt.InterpolationMode.LINEAR
        layer.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
        layer.exclude_outside = False
        return layer.get_output(0)


def _attention(
    g: GraphBuilder,
    hidden_states: trt.ITensor,
    weights: dict[str, np.ndarray],
    prefix: str,
    config: EomtConfig,
    attention_mask: trt.ITensor | None,
    rotary: tuple[trt.ITensor, trt.ITensor] | None,
) -> trt.ITensor:
    batch, seq_len, hidden = g.shape(hidden_states)
    heads = config.num_attention_heads
    head_dim = hidden // heads
    scale = float(head_dim**-0.5)

    def split(tensor: trt.ITensor) -> trt.ITensor:
        return g.shuffle(
            tensor, reshape=(batch, seq_len, heads, head_dim), second_transpose=(0, 2, 1, 3)
        )

    def rotate(tensor: trt.ITensor) -> trt.ITensor:
        cos, sin = rotary
        half_width = head_dim // 2
        half_shape = (batch, heads, seq_len, half_width)
        left = g.slice_static(tensor, (0, 0, 0, 0), half_shape)
        right = g.slice_static(tensor, (0, 0, 0, half_width), half_shape)
        rotated = g.concat([g.mul(right, g.scalar(-1.0, 4, g.work)), left], axis=3)
        return g.add(g.mul(tensor, cos), g.mul(rotated, sin))

    q = split(
        g.linear(
            hidden_states, weights[f"{prefix}.q_proj.weight"], weights[f"{prefix}.q_proj.bias"]
        )
    )
    k = split(
        g.linear(
            hidden_states, weights[f"{prefix}.k_proj.weight"], weights.get(f"{prefix}.k_proj.bias")
        )
    )
    v = split(
        g.linear(
            hidden_states, weights[f"{prefix}.v_proj.weight"], weights[f"{prefix}.v_proj.bias"]
        )
    )
    if rotary is not None:
        q = rotate(q)
        k = rotate(k)

    scores = g.mul(g.matmul(q, k, transpose_right=True), g.scalar(scale, 4, g.work))
    if attention_mask is not None:
        scores = g.add(scores, attention_mask)
    probs = g.softmax(scores, axis=3)
    context = g.matmul(probs, v)
    merged = g.shuffle(context, first_transpose=(0, 2, 1, 3), reshape=(batch, seq_len, hidden))
    out = "o_proj" if rotary is not None else "out_proj"
    return g.linear(merged, weights[f"{prefix}.{out}.weight"], weights[f"{prefix}.{out}.bias"])


def _layer(
    g: GraphBuilder,
    hidden_states: trt.ITensor,
    weights: dict[str, np.ndarray],
    index: int,
    config: EomtConfig,
    attention_mask: trt.ITensor | None,
    rotary: tuple[trt.ITensor, trt.ITensor] | None,
) -> trt.ITensor:
    prefix = f"layers.{index}"
    normed = g.layer_norm(
        hidden_states,
        weights[f"{prefix}.norm1.weight"],
        weights[f"{prefix}.norm1.bias"],
        config.layer_norm_eps,
    )
    attn = _attention(g, normed, weights, f"{prefix}.attention", config, attention_mask, rotary)
    ls1 = g.constant(
        weights[f"{prefix}.layer_scale1.lambda1"].reshape(1, 1, config.hidden_size), g.work
    )
    hidden_states = g.add(g.cast(g.mul(attn, ls1), trt.float32), hidden_states)

    normed2 = g.layer_norm(
        hidden_states,
        weights[f"{prefix}.norm2.weight"],
        weights[f"{prefix}.norm2.bias"],
        config.layer_norm_eps,
    )
    up, down = ("up_proj", "down_proj") if rotary is not None else ("fc1", "fc2")
    mlp = g.linear(
        normed2, weights[f"{prefix}.mlp.{up}.weight"], weights[f"{prefix}.mlp.{up}.bias"]
    )
    mlp = g.gelu(mlp)
    shrink = MLP_OUTPUT_SHRINK if g.work != trt.float32 else 1.0
    mlp = g.linear(
        mlp,
        weights[f"{prefix}.mlp.{down}.weight"] / np.float32(shrink),
        weights[f"{prefix}.mlp.{down}.bias"] / np.float32(shrink),
    )
    ls2 = g.constant(
        weights[f"{prefix}.layer_scale2.lambda1"].reshape(1, 1, config.hidden_size) * shrink
    )
    return g.add(g.mul(g.cast(mlp, trt.float32), ls2), hidden_states)


def _predict(
    g: GraphBuilder,
    norm_hidden_states: trt.ITensor,
    weights: dict[str, np.ndarray],
    config: EomtConfig,
    *,
    need_class_logits: bool,
) -> tuple[trt.ITensor, trt.ITensor | None]:
    hidden = config.hidden_size
    queries = config.num_queries
    grid = config.grid_size
    mask_size = config.mask_size

    query_tokens = g.slice_static(norm_hidden_states, (0, 0, 0), (1, queries, hidden))
    class_logits = (
        g.linear(query_tokens, weights["class_predictor.weight"], weights["class_predictor.bias"])
        if need_class_logits
        else None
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
    if class_logits is not None:
        class_logits = g.cast(class_logits, trt.float32)
    return g.cast(mask_logits, trt.float32), class_logits


def _build_attention_mask(
    g: GraphBuilder, mask_logits: trt.ITensor, config: EomtConfig
) -> trt.ITensor:
    """Reproduce EomtForUniversalSegmentation's deterministic 4D attention mask (`prob >= 1.0`).

    The mask is built in float32 and cast to the work type once; in fp16 and bf16 the `-1e9` of a
    blocked entry becomes a large negative or `-inf`, so the softmax still gives it zero weight
    (every row keeps its unmasked prefix columns).
    """

    queries = config.num_queries
    encoder_start = queries + config.num_prefix_tokens
    num_patches = config.num_patches
    seq_len = encoder_start + num_patches

    interpolated = g.resize_bilinear(mask_logits, config.grid_size, config.grid_size)
    interp_flat = g.shuffle(interpolated, reshape=(1, 1, queries, num_patches))
    positive = g.greater(interp_flat, g.scalar(0.0, 4))
    query_to_patches = g.select(positive, g.scalar(1.0, 4), g.scalar(-1e9, 4))

    ones_q_prefix = g.constant(np.ones((1, 1, queries, encoder_start), dtype=np.float32))
    top_rows = g.concat([ones_q_prefix, query_to_patches], axis=3)
    bottom_rows = g.constant(np.ones((1, 1, seq_len - queries, seq_len), dtype=np.float32))
    return g.cast(g.concat([top_rows, bottom_rows], axis=2), g.work)


def build_network(
    network: trt.INetworkDefinition,
    pixels: trt.ITensor,
    weights: dict[str, np.ndarray],
    config: EomtConfig,
    work: trt.DataType = trt.float32,
) -> tuple[GraphBuilder, trt.ITensor]:
    """Build the full EoMT graph and return `(GraphBuilder, semantic_scores)`.

    ``work`` is the TensorRT type of the transformer layers and heads (fp32 or fp16).
    """

    g = GraphBuilder(network, work)
    hidden = config.hidden_size
    num_patches = config.num_patches
    patch_projection = "embeddings.patch_embeddings"
    if config.rope_theta is None:
        patch_projection += ".projection"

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
    if config.rope_theta is None:
        pos_embed = g.constant(
            weights["embeddings.position_embeddings.weight"].reshape(1, num_patches, hidden)
        )
        patch_tokens = g.add(patch_tokens, pos_embed)

    prefix_parts = [g.constant(weights["embeddings.cls_token"])]
    if config.num_register_tokens > 0:
        prefix_parts.append(g.constant(weights["embeddings.register_tokens"]))
    prefix_parts.append(patch_tokens)
    hidden_states = g.concat(prefix_parts, axis=1)

    query_start_layer = config.num_hidden_layers - config.num_blocks
    attn_mask_probs = weights["attn_mask_probs"].tolist()
    attention_mask: trt.ITensor | None = None
    rotary = None
    query_rotary = None
    if config.rope_theta is not None:
        cos, sin = rotary_tables(config, config.num_prefix_tokens)
        rotary = g.constant(cos, g.work), g.constant(sin, g.work)
        cos, sin = rotary_tables(config, config.num_prefix_tokens + config.num_queries)
        query_rotary = g.constant(cos, g.work), g.constant(sin, g.work)

    for idx in range(config.num_hidden_layers):
        if idx == query_start_layer:
            queries_tensor = g.constant(
                weights["query.weight"].reshape(1, config.num_queries, hidden)
            )
            hidden_states = g.concat([queries_tensor, hidden_states], axis=1)
            rotary = query_rotary

        if idx >= query_start_layer and attn_mask_probs[idx - query_start_layer] > 0.0:
            norm_hidden = g.layer_norm(
                hidden_states,
                weights["layernorm.weight"],
                weights["layernorm.bias"],
                config.layer_norm_eps,
            )
            intermediate_masks, _ = _predict(
                g, norm_hidden, weights, config, need_class_logits=False
            )
            attention_mask = _build_attention_mask(g, intermediate_masks, config)

        hidden_states = _layer(g, hidden_states, weights, idx, config, attention_mask, rotary)

    sequence_output = g.layer_norm(
        hidden_states,
        weights["layernorm.weight"],
        weights["layernorm.bias"],
        config.layer_norm_eps,
    )
    mask_logits, class_logits = _predict(
        g, sequence_output, weights, config, need_class_logits=True
    )
    assert class_logits is not None

    upsampled_masks = g.resize_bilinear(mask_logits, config.image_size, config.image_size)
    class_probs_full = g.softmax(class_logits, axis=2)
    class_probs = g.slice_static(
        class_probs_full, (0, 0, 0), (1, config.num_queries, config.num_labels)
    )
    mask_probs = g.sigmoid(upsampled_masks)
    mask_probs_flat = g.shuffle(
        mask_probs, reshape=(1, config.num_queries, config.image_size * config.image_size)
    )
    scores_flat = g.matmul(class_probs, mask_probs_flat, transpose_left=True)
    semantic_scores = g.shuffle(
        scores_flat, reshape=(1, config.num_labels, config.image_size, config.image_size)
    )
    return g, semantic_scores
