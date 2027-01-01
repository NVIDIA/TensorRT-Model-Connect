# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the AnyFlow Hugging Face UMT5 encoder using native TensorRT layers."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import ml_dtypes
import numpy as np
import tensorrt as trt

from .checkpoint import load_tensor, open_weights
from .model_config import TEXT_TOKENS
from .quantization import fp8_weight


@dataclass(frozen=True)
class Umt5EncoderConfig:
    """Shape and numerical contract for the AnyFlow UMT5 encoder."""

    vocab_size: int = 256384
    hidden_size: int = 4096
    attention_size: int = 4096
    ffn_size: int = 10240
    num_heads: int = 64
    num_layers: int = 24
    num_buckets: int = 32
    relative_attention_max_distance: int = 128
    sequence_length: int = TEXT_TOKENS
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if self.attention_size % self.num_heads:
            raise ValueError("attention_size must be divisible by num_heads")
        for name in (
            "vocab_size",
            "hidden_size",
            "attention_size",
            "ffn_size",
            "num_heads",
            "num_layers",
            "num_buckets",
            "relative_attention_max_distance",
            "sequence_length",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def head_size(self) -> int:
        return self.attention_size // self.num_heads


ANYFLOW_UMT5 = Umt5EncoderConfig()


def relative_position_buckets(
    query_length: int,
    key_length: int,
    *,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> np.ndarray:
    """Match upstream ``T5RelativeEmbedding`` bidirectional bucketing."""

    if num_buckets < 2 or num_buckets % 2:
        raise ValueError("bidirectional T5 num_buckets must be positive and even")
    half_buckets = num_buckets // 2
    max_exact = half_buckets // 2
    if max_exact < 1 or max_distance <= max_exact:
        raise ValueError("max_distance must be greater than num_buckets // 4")

    relative = (
        np.arange(key_length, dtype=np.int64)[None, :]
        - np.arange(query_length, dtype=np.int64)[:, None]
    )
    buckets = (relative > 0).astype(np.int64) * half_buckets
    distance = np.abs(relative)
    # Clamp before log so position zero has a defined unused large bucket.
    logarithmic = max_exact + (
        np.log(np.maximum(distance, 1).astype(np.float32) / max_exact)
        / math.log(max_distance / max_exact)
        * (half_buckets - max_exact)
    ).astype(np.int64)
    logarithmic = np.minimum(logarithmic, half_buckets - 1)
    buckets += np.where(distance < max_exact, distance, logarithmic)
    return np.ascontiguousarray(buckets, dtype=np.int32)


def _cast(network: Any, tensor: Any, dtype: Any) -> Any:
    if tensor.dtype == dtype:
        return tensor
    return network.add_cast(tensor, dtype).get_output(0)


def _bf16_constant(
    network: Any,
    value: Any,
    refs: list[np.ndarray],
    trt: Any,
) -> Any:
    array = np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16)
    refs.append(array)
    weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
    return network.add_constant(tuple(array.shape), weights).get_output(0)


def _fp32_constant(network: Any, value: Any) -> Any:
    array = np.ascontiguousarray(value, dtype=np.float32)
    return network.add_constant(tuple(array.shape), array).get_output(0)


def _int32_constant(network: Any, value: Any) -> Any:
    array = np.ascontiguousarray(value, dtype=np.int32)
    return network.add_constant(tuple(array.shape), array).get_output(0)


def _linear_bf16(
    network: Any,
    x: Any,
    weight: np.ndarray,
    refs: list[np.ndarray],
    trt: Any,
    *,
    fp8: bool = False,
) -> Any:
    """Bias-free source linear using native PyTorch ``[out, in]`` weights.

    With ``fp8`` the weight is stored as FP8 and dequantized to BF16 (W8A16).
    """

    x = _cast(network, x, trt.bfloat16)
    rhs = (
        fp8_weight(network, weight, refs, trt)
        if fp8
        else _bf16_constant(network, weight, refs, trt)
    )
    return network.add_matrix_multiply(
        x,
        trt.MatrixOperation.NONE,
        rhs,
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)


def _native_bf16_barrier(network: Any, x: Any, name: str, trt: Any) -> Any:
    """Preserve a BF16 rounding boundary with TensorRT's native API.

    TensorRT's native ``mark_debug`` API prevents fusion across the marked
    tensor. Runtime emission remains disabled unless a caller opts in to tensor
    debugging, so this does not add an engine binding or a copy.
    """

    x = _cast(network, x, trt.bfloat16)
    x.name = name
    if not network.mark_debug(x):
        raise RuntimeError(f"Could not preserve native BF16 boundary {name!r}")
    return x


def _rms_norm_bf16(
    network: Any,
    x: Any,
    weight: np.ndarray,
    hidden_size: int,
    epsilon: float,
    refs: list[np.ndarray],
    trt: Any,
) -> Any:
    """Implement the precise FP32 -> BF16 -> BF16 upstream RMSNorm path."""

    x_fp32 = _cast(network, x, trt.float32)
    squared = network.add_elementwise(x_fp32, x_fp32, trt.ElementWiseOperation.PROD).get_output(0)
    mean = network.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
    epsilon_tensor = _fp32_constant(network, np.full((1, 1), epsilon, dtype=np.float32))
    variance = network.add_elementwise(
        mean, epsilon_tensor, trt.ElementWiseOperation.SUM
    ).get_output(0)
    root = network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
    inverse = network.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
    normalized = network.add_elementwise(x_fp32, inverse, trt.ElementWiseOperation.PROD).get_output(
        0
    )
    # Upstream casts normalized values to the BF16 parameter dtype before the
    # affine multiply.  Do not move this cast after the multiply.
    normalized = _cast(network, normalized, trt.bfloat16)
    gamma = _bf16_constant(network, np.asarray(weight).reshape(1, hidden_size), refs, trt)
    return network.add_elementwise(normalized, gamma, trt.ElementWiseOperation.PROD).get_output(0)


def _gelu_bf16(
    network: Any,
    x: Any,
    refs: list[np.ndarray],
    trt: Any,
    *,
    barrier_prefix: str,
) -> Any:
    """Upstream Wan GELU with native, non-fusible BF16 boundaries."""

    x = _cast(network, x, trt.bfloat16)
    x = _native_bf16_barrier(network, x, f"{barrier_prefix}_input", trt)
    square = network.add_elementwise(x, x, trt.ElementWiseOperation.PROD).get_output(0)
    square = _native_bf16_barrier(network, square, f"{barrier_prefix}_square", trt)
    cube = network.add_elementwise(square, x, trt.ElementWiseOperation.PROD).get_output(0)
    cube = _native_bf16_barrier(network, cube, f"{barrier_prefix}_cube", trt)

    cubic = network.add_elementwise(
        _cast(network, cube, trt.float32),
        _fp32_constant(network, np.full((1, 1), 0.044715, dtype=np.float32)),
        trt.ElementWiseOperation.PROD,
    ).get_output(0)
    cubic = _native_bf16_barrier(network, cubic, f"{barrier_prefix}_cubic", trt)
    polynomial = network.add_elementwise(x, cubic, trt.ElementWiseOperation.SUM).get_output(0)
    polynomial = _native_bf16_barrier(network, polynomial, f"{barrier_prefix}_polynomial", trt)

    tanh_input = network.add_elementwise(
        _cast(network, polynomial, trt.float32),
        _fp32_constant(
            network,
            np.full((1, 1), math.sqrt(2.0 / math.pi), dtype=np.float32),
        ),
        trt.ElementWiseOperation.PROD,
    ).get_output(0)
    tanh_input = _native_bf16_barrier(network, tanh_input, f"{barrier_prefix}_tanh_input", trt)
    tanh_output = network.add_activation(
        _cast(network, tanh_input, trt.float32), trt.ActivationType.TANH
    ).get_output(0)
    tanh_output = _native_bf16_barrier(network, tanh_output, f"{barrier_prefix}_tanh_output", trt)

    one = _bf16_constant(network, np.ones((1, 1), dtype=np.float32), refs, trt)
    shifted = network.add_elementwise(one, tanh_output, trt.ElementWiseOperation.SUM).get_output(0)
    shifted = _native_bf16_barrier(network, shifted, f"{barrier_prefix}_shifted", trt)
    scaled_x = network.add_elementwise(
        _cast(network, x, trt.float32),
        _fp32_constant(network, np.full((1, 1), 0.5, dtype=np.float32)),
        trt.ElementWiseOperation.PROD,
    ).get_output(0)
    scaled_x = _native_bf16_barrier(network, scaled_x, f"{barrier_prefix}_scaled_x", trt)
    result = network.add_elementwise(scaled_x, shifted, trt.ElementWiseOperation.PROD).get_output(0)
    return _native_bf16_barrier(network, result, f"{barrier_prefix}_output", trt)


def _relative_attention_bias(
    network: Any,
    weight: np.ndarray,
    bucket_indices: Any,
    model: Umt5EncoderConfig,
    refs: list[np.ndarray],
    trt: Any,
) -> Any:
    table = _bf16_constant(network, weight, refs, trt)
    gathered = network.add_gather(table, bucket_indices, 0).get_output(0)
    # [S,S,H] -> [1,H,S,S]
    shuffle = network.add_shuffle(gathered)
    shuffle.first_transpose = trt.Permutation([2, 0, 1])
    shuffle.reshape_dims = (
        1,
        model.num_heads,
        model.sequence_length,
        model.sequence_length,
    )
    return shuffle.get_output(0)


def _mask_attention_bias(
    network: Any,
    position_bias: Any,
    attention_mask: Any,
    model: Umt5EncoderConfig,
    refs: list[np.ndarray],
    trt: Any,
) -> Any:
    zero_i32 = _int32_constant(network, np.zeros((1, 1), dtype=np.int32))
    is_padding = network.add_elementwise(
        attention_mask, zero_i32, trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    mask_4d = network.add_shuffle(is_padding)
    mask_4d.reshape_dims = (1, 1, 1, model.sequence_length)
    minimum = _bf16_constant(
        network,
        np.full(
            (1, 1, 1, 1),
            ml_dtypes.finfo(ml_dtypes.bfloat16).min,
        ),
        refs,
        trt,
    )
    return network.add_select(mask_4d.get_output(0), minimum, position_bias).get_output(0)


def _rows_to_heads(network: Any, x: Any, model: Umt5EncoderConfig, trt: Any) -> Any:
    shuffle = network.add_shuffle(x)
    shuffle.reshape_dims = (
        1,
        model.sequence_length,
        model.num_heads,
        model.head_size,
    )
    shuffle.second_transpose = trt.Permutation([0, 2, 1, 3])
    return shuffle.get_output(0)


def _heads_to_rows(network: Any, x: Any, model: Umt5EncoderConfig, trt: Any) -> Any:
    shuffle = network.add_shuffle(x)
    shuffle.first_transpose = trt.Permutation([0, 2, 1, 3])
    shuffle.reshape_dims = (model.sequence_length, model.attention_size)
    return shuffle.get_output(0)


def _self_attention_bf16(
    network: Any,
    x: Any,
    position_bias: Any,
    weights: Mapping[str, np.ndarray],
    prefix: str,
    model: Umt5EncoderConfig,
    refs: list[np.ndarray],
    trt: Any,
    *,
    barrier_prefix: str,
    fp8: bool = False,
) -> Any:
    projected = []
    for projection in ("q", "k", "v"):
        value = _linear_bf16(
            network, x, weights[f"{prefix}.{projection}.weight"], refs, trt, fp8=fp8
        )
        value = _native_bf16_barrier(
            network, value, f"{barrier_prefix}_{projection}_projection", trt
        )
        projected.append(_rows_to_heads(network, value, model, trt))
    q, k, v = projected
    # UMT5 deliberately has no 1/sqrt(head_size) scaling.
    logits = network.add_matrix_multiply(
        q,
        trt.MatrixOperation.NONE,
        k,
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    logits = _native_bf16_barrier(network, logits, f"{barrier_prefix}_qk_logits", trt)
    logits = network.add_elementwise(
        logits, position_bias, trt.ElementWiseOperation.SUM
    ).get_output(0)
    logits = _native_bf16_barrier(network, logits, f"{barrier_prefix}_biased_logits", trt)
    probabilities_fp32 = network.add_softmax(_cast(network, logits, trt.float32))
    probabilities_fp32.axes = 1 << 3
    probabilities = _cast(network, probabilities_fp32.get_output(0), trt.bfloat16)
    probabilities = _native_bf16_barrier(
        network, probabilities, f"{barrier_prefix}_probabilities", trt
    )
    context = network.add_matrix_multiply(
        probabilities,
        trt.MatrixOperation.NONE,
        v,
        trt.MatrixOperation.NONE,
    ).get_output(0)
    context = _native_bf16_barrier(network, context, f"{barrier_prefix}_pv_context", trt)
    context = _heads_to_rows(network, context, model, trt)
    output = _linear_bf16(network, context, weights[f"{prefix}.o.weight"], refs, trt, fp8=fp8)
    return _native_bf16_barrier(network, output, f"{barrier_prefix}_attention_output", trt)


def build_umt5_encoder_engine(
    weights: Mapping[str, np.ndarray],
    *,
    model: Umt5EncoderConfig = ANYFLOW_UMT5,
    verbose: bool = False,
    fp8: bool = False,
) -> bytes:
    """Build the fixed-shape, plugin-free UMT5 TensorRT plan.

    ``fp8`` stores the weights of every encoder linear as FP8 (``quantization.py``).
    """

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    build_config = builder.create_builder_config()
    build_config.builder_optimization_level = 1
    build_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 32 << 30)
    if fp8:
        # Name the FP8 weights and kernels in the plan inspector.
        build_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    input_ids = network.add_input("input_ids", trt.int32, (1, model.sequence_length))
    attention_mask = network.add_input("attention_mask", trt.int32, (1, model.sequence_length))

    # Keep BF16 arrays alive until TensorRT has serialized the network.
    weight_refs: list[np.ndarray] = []
    embedding = _bf16_constant(network, weights["embedding.weight"], weight_refs, trt)
    gathered = network.add_gather(embedding, input_ids, 0).get_output(0)
    hidden_shuffle = network.add_shuffle(gathered)
    hidden_shuffle.reshape_dims = (model.sequence_length, model.hidden_size)
    hidden = hidden_shuffle.get_output(0)

    buckets = relative_position_buckets(
        model.sequence_length,
        model.sequence_length,
        num_buckets=model.num_buckets,
        max_distance=model.relative_attention_max_distance,
    )
    bucket_indices = _int32_constant(network, buckets)

    for index in range(model.num_layers):
        prefix = f"layers.{index}"
        normed = _rms_norm_bf16(
            network,
            hidden,
            weights[f"{prefix}.attention_norm.weight"],
            model.hidden_size,
            model.epsilon,
            weight_refs,
            trt,
        )
        normed = _native_bf16_barrier(
            network,
            normed,
            f"anyflow_umt5_layer_{index}_attention_norm",
            trt,
        )
        position_bias = _relative_attention_bias(
            network,
            weights[f"{prefix}.relative_attention_bias.weight"],
            bucket_indices,
            model,
            weight_refs,
            trt,
        )
        position_bias = _mask_attention_bias(
            network,
            position_bias,
            attention_mask,
            model,
            weight_refs,
            trt,
        )
        attention_output = _self_attention_bf16(
            network,
            normed,
            position_bias,
            weights,
            f"{prefix}.attention",
            model,
            weight_refs,
            trt,
            barrier_prefix=f"anyflow_umt5_layer_{index}",
            fp8=fp8,
        )
        hidden = network.add_elementwise(
            hidden, attention_output, trt.ElementWiseOperation.SUM
        ).get_output(0)
        hidden = _native_bf16_barrier(
            network,
            hidden,
            f"anyflow_umt5_layer_{index}_attention_residual",
            trt,
        )

        normed = _rms_norm_bf16(
            network,
            hidden,
            weights[f"{prefix}.ffn_norm.weight"],
            model.hidden_size,
            model.epsilon,
            weight_refs,
            trt,
        )
        normed = _native_bf16_barrier(
            network,
            normed,
            f"anyflow_umt5_layer_{index}_ffn_norm",
            trt,
        )
        fc1 = _linear_bf16(
            network, normed, weights[f"{prefix}.ffn.fc1.weight"], weight_refs, trt, fp8=fp8
        )
        fc1 = _native_bf16_barrier(network, fc1, f"anyflow_umt5_layer_{index}_fc1", trt)
        gate = _linear_bf16(
            network, normed, weights[f"{prefix}.ffn.gate.weight"], weight_refs, trt, fp8=fp8
        )
        gate = _gelu_bf16(
            network,
            gate,
            weight_refs,
            trt,
            barrier_prefix=f"anyflow_umt5_layer_{index}_source_gelu",
        )
        gated = network.add_elementwise(fc1, gate, trt.ElementWiseOperation.PROD).get_output(0)
        gated = _native_bf16_barrier(network, gated, f"anyflow_umt5_layer_{index}_gated_ffn", trt)
        ffn_output = _linear_bf16(
            network,
            gated,
            weights[f"{prefix}.ffn.fc2.weight"],
            weight_refs,
            trt,
            fp8=fp8,
        )
        ffn_output = _native_bf16_barrier(
            network, ffn_output, f"anyflow_umt5_layer_{index}_ffn_output", trt
        )
        hidden = network.add_elementwise(
            hidden, ffn_output, trt.ElementWiseOperation.SUM
        ).get_output(0)
        hidden = _native_bf16_barrier(
            network, hidden, f"anyflow_umt5_layer_{index}_ffn_residual", trt
        )

    hidden = _rms_norm_bf16(
        network,
        hidden,
        weights["final_norm.weight"],
        model.hidden_size,
        model.epsilon,
        weight_refs,
        trt,
    )
    hidden = _native_bf16_barrier(network, hidden, "anyflow_umt5_final_norm", trt)
    output_shape = network.add_shuffle(hidden)
    output_shape.reshape_dims = (1, model.sequence_length, model.hidden_size)
    output = _cast(network, output_shape.get_output(0), trt.float32)
    output.name = "text_embeddings"
    network.mark_output(output)

    plan = builder.build_serialized_network(network, build_config)
    if plan is None:
        raise RuntimeError("TensorRT failed to serialize the AnyFlow UMT5 encoder")
    return bytes(plan)


def build_text_encoder(checkpoint, *, verbose=False, fp8=False) -> bytes:
    model = ANYFLOW_UMT5
    width, ffn = model.hidden_size, model.ffn_size
    schema = {
        "embedding.weight": ("shared.weight", (model.vocab_size, width)),
        "final_norm.weight": ("encoder.final_layer_norm.weight", (width,)),
    }
    for i in range(model.num_layers):
        family = f"layers.{i}"
        hf = f"encoder.block.{i}.layer"
        schema.update(
            {
                f"{family}.attention_norm.weight": (f"{hf}.0.layer_norm.weight", (width,)),
                f"{family}.ffn_norm.weight": (f"{hf}.1.layer_norm.weight", (width,)),
                f"{family}.relative_attention_bias.weight": (
                    f"{hf}.0.SelfAttention.relative_attention_bias.weight",
                    (model.num_buckets, model.num_heads),
                ),
            }
        )
        for name in ("q", "k", "v", "o"):
            schema[f"{family}.attention.{name}.weight"] = (
                f"{hf}.0.SelfAttention.{name}.weight",
                (width, width),
            )
        for native, upstream, shape in (
            ("gate", "wi_0", (ffn, width)),
            ("fc1", "wi_1", (ffn, width)),
            ("fc2", "wo", (width, ffn)),
        ):
            schema[f"{family}.ffn.{native}.weight"] = (
                f"{hf}.1.DenseReluDense.{upstream}.weight",
                shape,
            )
    with open_weights(checkpoint, "model") as readers:
        if set(readers) != {name for name, _ in schema.values()}:
            raise ValueError("UMT5 checkpoint tensor inventory does not match AnyFlow 1.3B")
        weights = {key: load_tensor(readers, name, shape) for key, (name, shape) in schema.items()}
        return build_umt5_encoder_engine(weights, verbose=verbose, fp8=fp8)
