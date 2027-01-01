# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT graph for the AnyFlow bidirectional flow-map transformer."""

import math

import ml_dtypes
import numpy as np
import tensorrt as trt

from .checkpoint import load_tensor, open_weights
from .model_config import TEXT_TOKENS

_WIDTH = 1536
_HEADS = 12
_HEAD_WIDTH = 128
_FFN_WIDTH = 8960
_TEXT_WIDTH = 4096
_TIME_WIDTH = 256
_LATENT_CHANNELS = 16
_PATCH_WIDTH = 4 * _LATENT_CHANNELS
_EPSILON = 1e-6
_GATE = np.float32(0.25)
_BIAS_COLUMNS = 8


def _rope(grid: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    coords = np.indices(grid, dtype=np.float64).reshape(3, -1)
    bands = (22, 21, 21)
    angles = np.concatenate(
        [coord[:, None] * 10000 ** (-np.arange(size) / size) for coord, size in zip(coords, bands)],
        axis=1,
    )
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


class _Graph:
    def __init__(self, network, readers):
        self.network = network
        self.readers = readers
        self.constants = []
        self.used_weights = set()

    def const(self, values, *, dtype=np.float32):
        array = np.ascontiguousarray(values, dtype=dtype)
        self.constants.append(array)
        if array.dtype == ml_dtypes.bfloat16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = array
        return self.network.add_constant(tuple(array.shape), weights).get_output(0)

    def cast(self, values, dtype):
        if values.dtype == dtype:
            return values
        return self.network.add_cast(values, dtype).get_output(0)

    def add(self, left, right):
        return self.network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(self, left, right):
        return self.network.add_elementwise(left, right, trt.ElementWiseOperation.PROD).get_output(
            0
        )

    def shuffle(self, values, shape, *, order=None, before=False):
        layer = self.network.add_shuffle(values)
        layer.reshape_dims = shape
        if order is not None:
            if before:
                layer.first_transpose = trt.Permutation(order)
            else:
                layer.second_transpose = trt.Permutation(order)
        return layer.get_output(0)

    def weights(self, name, shape):
        self.used_weights.add(name)
        return load_tensor(self.readers, name, shape)

    def linear(self, values, name, in_features, out_features, *, fp32=False, weight_shape=None):
        weights = self.weights(f"{name}.weight", weight_shape or (out_features, in_features))
        bias = self.weights(f"{name}.bias", (out_features,))
        weights = weights.reshape(out_features, in_features)
        if fp32:
            product = self.network.add_matrix_multiply(
                self.cast(values, trt.float32),
                trt.MatrixOperation.NONE,
                self.const(weights),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
            return self.add(product, self.const(bias.reshape(1, -1)))
        # Run a BF16 tensor-core GEMM with the bias folded into it: the input
        # gets a column of ones (padded to 8 columns for alignment) and the
        # weight the bias column. The FP32 accumulator then holds the product
        # plus the bias and is rounded to BF16 once, as in the reference
        # linear. FP32 operands select FP32 FFMA GEMMs, about 10x slower.
        rows = values.shape[0]
        ones = np.zeros((rows, _BIAS_COLUMNS), dtype=np.float32)
        ones[:, 0] = 1.0
        augmented = self.network.add_concatenation(
            [self.cast(values, trt.bfloat16), self.const(ones, dtype=ml_dtypes.bfloat16)]
        )
        augmented.axis = 1
        rhs = np.zeros((out_features, in_features + _BIAS_COLUMNS), dtype=np.float32)
        rhs[:, :in_features] = weights
        rhs[:, in_features] = bias
        return self.network.add_matrix_multiply(
            augmented.get_output(0),
            trt.MatrixOperation.NONE,
            self.const(rhs, dtype=ml_dtypes.bfloat16),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def silu(self, values):
        full = self.cast(values, trt.float32)
        sigmoid = self.network.add_activation(full, trt.ActivationType.SIGMOID).get_output(0)
        return self.cast(self.mul(full, sigmoid), values.dtype)

    def gelu(self, values):
        full = self.cast(values, trt.float32)
        result = self.network.add_activation(full, trt.ActivationType.GELU_TANH).get_output(0)
        return self.cast(result, values.dtype)

    def layer_norm(self, values, prefix=None):
        weights = self.weights(f"{prefix}.weight", (_WIDTH,)) if prefix else np.ones(_WIDTH)
        bias = self.weights(f"{prefix}.bias", (_WIDTH,)) if prefix else np.zeros(_WIDTH)
        norm = self.network.add_normalization_v2(
            self.cast(values, trt.float32),
            self.const(weights.reshape(1, -1)),
            self.const(bias.reshape(1, -1)),
            1 << 1,
        )
        norm.epsilon = _EPSILON
        return norm.get_output(0)

    def rms_norm(self, values, prefix, *, scale_query=False):
        full = self.cast(values, trt.float32)
        squares = self.mul(full, full)
        mean = self.network.add_reduce(squares, trt.ReduceOperation.AVG, 1 << 1, True)
        shifted = self.add(mean.get_output(0), self.const([[_EPSILON]]))
        root = self.network.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
        reciprocal = self.network.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        norm = self.cast(self.mul(full, reciprocal), trt.bfloat16)
        weight = self.weights(f"{prefix}.weight", (_WIDTH,))
        gamma = self.const(weight.reshape(1, -1), dtype=ml_dtypes.bfloat16)
        if scale_query:
            return self.scale_query(
                self.mul(self.cast(norm, trt.float32), self.cast(gamma, trt.float32))
            )
        return self.mul(norm, gamma)

    def scale_query(self, values):
        dims = (1,) * len(values.shape)
        full = self.cast(values, trt.float32)
        scaled = self.mul(full, self.const(np.full(dims, 1.0 / math.sqrt(_HEAD_WIDTH))))
        return self.cast(scaled, trt.bfloat16)

    def heads(self, rows):
        swapped = self.shuffle(rows, (rows.shape[0], _HEADS, _HEAD_WIDTH), order=(1, 0, 2))
        return self.shuffle(swapped, (1, _HEADS, rows.shape[0], _HEAD_WIDTH))

    def rotary(self, heads, cos, sin, *, scale_query=False):
        full = self.cast(heads, trt.float32)
        rotary = self.network.add_rotary_embedding(full, cos, sin, True, _HEAD_WIDTH)
        values = rotary.get_output(0)
        return self.scale_query(values) if scale_query else self.cast(values, trt.bfloat16)

    def attention(self, rows, context, prefix, *, rotary=None):
        query = self.linear(rows, f"{prefix}.to_q", _WIDTH, _WIDTH)
        key = self.linear(context, f"{prefix}.to_k", _WIDTH, _WIDTH)
        value = self.linear(context, f"{prefix}.to_v", _WIDTH, _WIDTH)
        # TensorRT IAttention requires a pre-scaled query. Keep the scale FP32
        # and apply it before narrowing the result of Q normalization or RoPE.
        q = self.heads(self.rms_norm(query, f"{prefix}.norm_q", scale_query=rotary is None))
        k = self.heads(self.rms_norm(key, f"{prefix}.norm_k"))
        if rotary is not None:
            q = self.rotary(q, *rotary, scale_query=True)
            k = self.rotary(k, *rotary)
        layer = self.network.add_attention(
            q, k, self.heads(value), trt.AttentionNormalizationOp.SOFTMAX, False
        )
        if layer is None:
            raise RuntimeError("TensorRT could not create fused AnyFlow attention")
        layer.decomposable = False
        attended = self.shuffle(
            layer.get_output(0), (rows.shape[0], _WIDTH), order=(0, 2, 1, 3), before=True
        )
        return self.linear(attended, f"{prefix}.to_out.0", _WIDTH, _WIDTH)

    def timestep(self, features, name, *, fp32):
        first = self.linear(
            features, f"condition_embedder.{name}.linear_1", _TIME_WIDTH, _WIDTH, fp32=fp32
        )
        return self.linear(
            self.silu(first), f"condition_embedder.{name}.linear_2", _WIDTH, _WIDTH, fp32=fp32
        )

    def expand_condition(self, time, table_name, count, indices, *, shared_row=False):
        table = self.weights(table_name, (1, count, _WIDTH))
        result = []
        for i in range(count):
            shape = (time.shape[0], _WIDTH)
            if shared_row:
                chunk = time
            else:
                chunk = self.network.add_slice(time, (0, i * _WIDTH), shape, (1, 1)).get_output(0)
            row = self.add(
                self.cast(chunk, trt.float32),
                self.const(table[0, i].reshape(1, -1)),
            )
            result.append(self.network.add_gather(row, indices, 0).get_output(0))
        return result

    def modulate(self, rows, shift, scale):
        return self.cast(
            self.add(self.mul(self.layer_norm(rows), self.add(scale, self.const([[1.0]]))), shift),
            trt.bfloat16,
        )

    def residual(self, rows, update, gate):
        values = self.add(
            self.cast(rows, trt.float32), self.mul(self.cast(update, trt.float32), gate)
        )
        return self.cast(values, trt.bfloat16)


def _populate(network, readers, profile):
    graph = _Graph(network, readers)
    frames, _, h_lat, w_lat = profile.latent_shape
    _, h_patches, w_patches = profile.patch_grid
    frame_tokens = h_patches * w_patches
    tokens = frames * frame_tokens
    latents = network.add_input("latents", trt.float32, profile.latent_shape)
    context = network.add_input("context", trt.float32, (TEXT_TOKENS, _TEXT_WIDTH))
    source = network.add_input("source_time_features", trt.float32, (frames, _TIME_WIDTH))
    target = network.add_input("target_time_features", trt.float32, (1, _TIME_WIDTH))

    patches = graph.shuffle(
        latents, (frames, _LATENT_CHANNELS, h_patches, 2, w_patches, 2), order=(0, 2, 4, 1, 3, 5)
    )
    patches = graph.shuffle(patches, (tokens, _PATCH_WIDTH))
    rows = graph.linear(
        patches,
        "patch_embedding",
        _PATCH_WIDTH,
        _WIDTH,
        weight_shape=(_WIDTH, _LATENT_CHANNELS, 1, 2, 2),
    )
    context = graph.linear(
        context, "condition_embedder.text_embedder.linear_1", _TEXT_WIDTH, _WIDTH
    )
    context = graph.linear(
        graph.gelu(context), "condition_embedder.text_embedder.linear_2", _WIDTH, _WIDTH
    )

    source_time = graph.cast(graph.timestep(source, "time_embedder", fp32=True), trt.bfloat16)
    target_time = graph.timestep(target, "delta_embedder", fp32=False)
    fraction = graph.const([[_GATE]], dtype=ml_dtypes.bfloat16)
    complement = graph.const([[1.0 - _GATE]], dtype=ml_dtypes.bfloat16)
    time = graph.add(graph.mul(source_time, complement), graph.mul(target_time, fraction))
    time_proj = graph.linear(graph.silu(time), "condition_embedder.time_proj", _WIDTH, 6 * _WIDTH)
    frame_indices = graph.const(np.repeat(np.arange(frames), frame_tokens), dtype=np.int32)
    rotary = tuple(
        graph.const(values.reshape(1, tokens, _HEAD_WIDTH // 2))
        for values in _rope(profile.patch_grid)
    )

    for i in range(30):
        block = f"blocks.{i}"
        shift, scale, gate, ff_shift, ff_scale, ff_gate = graph.expand_condition(
            time_proj, f"{block}.scale_shift_table", 6, frame_indices
        )
        normed = graph.modulate(rows, shift, scale)
        update = graph.attention(normed, normed, f"{block}.attn1", rotary=rotary)
        rows = graph.residual(rows, update, gate)
        normed = graph.cast(graph.layer_norm(rows, f"{block}.norm2"), trt.bfloat16)
        rows = graph.add(rows, graph.attention(normed, context, f"{block}.attn2"))
        normed = graph.modulate(rows, ff_shift, ff_scale)
        update = graph.linear(normed, f"{block}.ffn.net.0.proj", _WIDTH, _FFN_WIDTH)
        update = graph.linear(graph.gelu(update), f"{block}.ffn.net.2", _FFN_WIDTH, _WIDTH)
        rows = graph.residual(rows, update, ff_gate)

    shift, scale = graph.expand_condition(
        time, "scale_shift_table", 2, frame_indices, shared_row=True
    )
    output = graph.linear(graph.modulate(rows, shift, scale), "proj_out", _WIDTH, _PATCH_WIDTH)
    output = graph.shuffle(
        output, (frames, h_patches, w_patches, 2, 2, _LATENT_CHANNELS), order=(0, 5, 1, 3, 2, 4)
    )
    output = graph.cast(graph.shuffle(output, profile.latent_shape), trt.float32)
    output.name = "velocity"
    network.mark_output(output)
    return graph


def _builder_config(builder):
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    return config


def build_denoiser(checkpoint, profile, *, verbose=False) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = _builder_config(builder)
    with open_weights(checkpoint, "diffusion_pytorch_model") as readers:
        graph = _populate(network, readers, profile)
        if set(readers) != graph.used_weights:
            unused = sorted(set(readers) - graph.used_weights)
            raise ValueError(f"Unknown AnyFlow denoiser checkpoint tensors: {unused[:8]}")
        plan = builder.build_serialized_network(network, config)
        del graph
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the AnyFlow denoiser")
    return bytes(plan)
