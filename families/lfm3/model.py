# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure TensorRT-Python fixed-step graph for dense LFM3 causal decoders."""

from __future__ import annotations
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
import numpy as np
import tensorrt as trt
from .native_kv_attention_builder import (
    NativeKvMasks,
    add_active_prefix_causal_masks,
    add_explicit_masked_grouped_query_attention,
)
from .checkpoint_mapper import WeightDict, load_lfm3_weights
from .config import DenseLfm3Config, validate_dense_lfm3_config
from .quantization import Lfm3QuantContext, calibrate_lfm3_fp8, configure_fp8_build

if TYPE_CHECKING:
    from .edge_llm.cli import LFM3BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def layer_tensor_name(stem: str, layer: int) -> str:
    return f"{stem}_{layer}"


def _precision_dtypes(precision: str) -> tuple[np.dtype, trt.DataType]:
    if precision == "fp16":
        return (np.dtype(np.float16), trt.float16)
    if precision == "bf16":
        return (np.dtype(np.float32), trt.bfloat16)
    raise ValueError("dense LFM3 supports only fp16 and bf16 builds")


def _cast(network: trt.INetworkDefinition, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
    if tensor.dtype == dtype:
        return tensor
    return network.add_cast(tensor, dtype).get_output(0)


def _constant(
    network: trt.INetworkDefinition,
    shape: tuple[int, ...],
    values: np.ndarray,
    *,
    np_dtype: np.dtype = np.dtype(np.float32),
) -> trt.ITensor:
    array = np.ascontiguousarray(values, dtype=np_dtype).reshape(shape)
    return network.add_constant(shape, trt.Weights(array)).get_output(0)


def _work_constant(
    network: trt.INetworkDefinition,
    shape: tuple[int, ...],
    values: np.ndarray,
    *,
    storage_dtype: np.dtype,
    work_dtype: trt.DataType,
) -> trt.ITensor:
    tensor = _constant(network, shape, values, np_dtype=storage_dtype)
    return _cast(network, tensor, work_dtype)


def _matmul(
    network: trt.INetworkDefinition,
    lhs: trt.ITensor,
    rhs: np.ndarray,
    *,
    lhs_width: int,
    rhs_width: int,
    storage_dtype: np.dtype,
    work_dtype: trt.DataType,
    name: str,
    quant_ctx: Lfm3QuantContext | None = None,
    weight_name: str | None = None,
) -> trt.ITensor:
    array = np.asarray(rhs)
    expected = (lhs_width, rhs_width)
    if tuple(array.shape) != expected:
        raise ValueError(
            f"mapped LFM3 weight {name} must have shape {expected}, got {tuple(array.shape)}"
        )
    if quant_ctx is not None and weight_name is not None and quant_ctx.should_quantize(weight_name):
        return quant_ctx.quantized_matmul(network, lhs, weight_name, name=name)
    rhs_tensor = _work_constant(
        network, expected, array, storage_dtype=storage_dtype, work_dtype=work_dtype
    )
    layer = network.add_matrix_multiply(
        lhs, trt.MatrixOperation.NONE, rhs_tensor, trt.MatrixOperation.NONE
    )
    if layer is None:
        raise RuntimeError(f"TensorRT failed to add LFM3 matmul {name}")
    layer.name = name
    return layer.get_output(0)


def _bias(
    network: trt.INetworkDefinition,
    tensor: trt.ITensor,
    values: np.ndarray | None,
    *,
    width: int,
    storage_dtype: np.dtype,
    work_dtype: trt.DataType,
) -> trt.ITensor:
    if values is None:
        return tensor
    if tuple(np.asarray(values).shape) != (width,):
        raise ValueError(f"mapped LFM3 bias must have shape ({width},)")
    bias = _work_constant(
        network, (1, width), values, storage_dtype=storage_dtype, work_dtype=work_dtype
    )
    return network.add_elementwise(tensor, bias, trt.ElementWiseOperation.SUM).get_output(0)


def _rms_norm(
    network: trt.INetworkDefinition,
    tensor: trt.ITensor,
    gamma: np.ndarray,
    *,
    width: int,
    epsilon: float,
    output_dtype: trt.DataType,
) -> trt.ITensor:
    if tuple(np.asarray(gamma).shape) != (width,):
        raise ValueError(f"mapped LFM3 RMSNorm weight must have shape ({width},)")
    fp32 = _cast(network, tensor, trt.float32)
    rank = len(tuple(fp32.shape))
    axes = 1 << rank - 1
    squared = network.add_elementwise(fp32, fp32, trt.ElementWiseOperation.PROD).get_output(0)
    mean = network.add_reduce(squared, trt.ReduceOperation.AVG, axes, True).get_output(0)
    eps_shape = (1,) * rank
    eps = _constant(network, eps_shape, np.full(eps_shape, epsilon, dtype=np.float32))
    variance = network.add_elementwise(mean, eps, trt.ElementWiseOperation.SUM).get_output(0)
    root = network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
    reciprocal = network.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
    normalized = network.add_elementwise(
        fp32, reciprocal, trt.ElementWiseOperation.PROD
    ).get_output(0)
    normalized = _cast(network, normalized, output_dtype)
    gamma_shape = (1,) * (rank - 1) + (width,)
    gamma_storage_dtype = (
        np.dtype(np.float16) if output_dtype == trt.float16 else np.dtype(np.float32)
    )
    gamma_tensor = _work_constant(
        network,
        gamma_shape,
        np.asarray(gamma, dtype=np.float32).reshape(gamma_shape),
        storage_dtype=gamma_storage_dtype,
        work_dtype=output_dtype,
    )
    scaled = network.add_elementwise(
        normalized, gamma_tensor, trt.ElementWiseOperation.PROD
    ).get_output(0)
    return scaled


def _per_head_rms_norm(
    network: trt.INetworkDefinition,
    tensor: trt.ITensor,
    gamma: np.ndarray,
    *,
    num_heads: int,
    head_dim: int,
    epsilon: float,
    output_dtype: trt.DataType,
) -> trt.ITensor:
    if tuple(np.asarray(gamma).shape) != (head_dim,):
        raise ValueError(f"mapped LFM3 QK norm must have shape ({head_dim},)")
    shaped = network.add_shuffle(tensor)
    shaped.reshape_dims = (1, num_heads, head_dim)
    normalized = _rms_norm(
        network,
        shaped.get_output(0),
        gamma,
        width=head_dim,
        epsilon=epsilon,
        output_dtype=output_dtype,
    )
    flattened = network.add_shuffle(normalized)
    flattened.reshape_dims = (1, num_heads * head_dim)
    return flattened.get_output(0)


def _silu(network: trt.INetworkDefinition, tensor: trt.ITensor) -> trt.ITensor:
    sigmoid = network.add_activation(tensor, trt.ActivationType.SIGMOID)
    return network.add_elementwise(
        tensor, sigmoid.get_output(0), trt.ElementWiseOperation.PROD
    ).get_output(0)


def _active_rope_cache(
    network: trt.INetworkDefinition,
    position_id: trt.ITensor,
    *,
    head_dim: int,
    rotary_dim: int,
    rope_theta: float,
    work_dtype: trt.DataType,
) -> tuple[trt.ITensor, trt.ITensor]:
    if head_dim % 2:
        raise ValueError("dense LFM3 RoPE requires an even head_dim")
    inverse_frequency = np.zeros(head_dim // 2, dtype=np.float32)
    inverse_frequency[: rotary_dim // 2] = 1.0 / (
        float(rope_theta) ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / float(head_dim))
    )
    position = _cast(network, position_id, trt.float32)
    position_column = network.add_shuffle(position)
    position_column.reshape_dims = (1, 1)
    inverse = _constant(network, (1, head_dim // 2), inverse_frequency.reshape(1, -1))
    angles = network.add_elementwise(
        position_column.get_output(0), inverse, trt.ElementWiseOperation.PROD
    ).get_output(0)
    cos = network.add_unary(angles, trt.UnaryOperation.COS).get_output(0)
    sin = network.add_unary(angles, trt.UnaryOperation.SIN).get_output(0)
    cos_3d = network.add_shuffle(cos)
    cos_3d.reshape_dims = (1, 1, head_dim // 2)
    sin_3d = network.add_shuffle(sin)
    sin_3d.reshape_dims = (1, 1, head_dim // 2)
    return (
        _cast(network, cos_3d.get_output(0), work_dtype),
        _cast(network, sin_3d.get_output(0), work_dtype),
    )


def _reshape_rows_to_heads(
    network: trt.INetworkDefinition, tensor: trt.ITensor, *, num_heads: int, head_dim: int
) -> trt.ITensor:
    shaped = network.add_shuffle(tensor)
    shaped.reshape_dims = (1, num_heads, 1, head_dim)
    return shaped.get_output(0)


def _reshape_heads_to_rows(
    network: trt.INetworkDefinition, tensor: trt.ITensor, *, width: int
) -> trt.ITensor:
    shaped = network.add_shuffle(tensor)
    shaped.reshape_dims = (1, width)
    return shaped.get_output(0)


def _apply_rope(
    network: trt.INetworkDefinition,
    tensor: trt.ITensor,
    cos_cache: trt.ITensor,
    sin_cache: trt.ITensor,
    *,
    num_heads: int,
    head_dim: int,
) -> trt.ITensor:
    heads = _reshape_rows_to_heads(network, tensor, num_heads=num_heads, head_dim=head_dim)
    output_dtype = tensor.dtype
    heads = _cast(network, heads, trt.float32)
    cos_cache = _cast(network, cos_cache, trt.float32)
    sin_cache = _cast(network, sin_cache, trt.float32)
    rope = network.add_rotary_embedding(heads, cos_cache, sin_cache, False, head_dim)
    if rope is None:
        raise RuntimeError("TensorRT failed to create LFM3 rotary embedding")
    return _reshape_heads_to_rows(
        network, _cast(network, rope.get_output(0), output_dtype), width=num_heads * head_dim
    )


def add_native_kv_attention(
    network: trt.INetworkDefinition,
    q: trt.ITensor,
    k_update: trt.ITensor,
    v_update: trt.ITensor,
    cache_k: trt.ITensor,
    cache_v: trt.ITensor,
    cache_write_indices: trt.ITensor,
    attention_masks: NativeKvMasks,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    work_dtype: trt.DataType,
    tag: str,
) -> dict[str, trt.ITensor]:
    """Use TensorRT's in-place KV update and explicit masked attention."""
    if work_dtype not in {trt.float16, trt.bfloat16}:
        raise ValueError("LFM3 native KV attention requires FP16 or BF16")
    k_4d = _reshape_rows_to_heads(network, k_update, num_heads=num_kv_heads, head_dim=head_dim)
    v_4d = _reshape_rows_to_heads(network, v_update, num_heads=num_kv_heads, head_dim=head_dim)
    update_k = network.add_kv_cache_update(
        cache_k, k_4d, cache_write_indices, trt.KVCacheMode.LINEAR
    )
    update_v = network.add_kv_cache_update(
        cache_v, v_4d, cache_write_indices, trt.KVCacheMode.LINEAR
    )
    if update_k is None or update_v is None:
        raise RuntimeError("TensorRT failed to create LFM3 KV-cache update layers")
    update_k.name = f"{tag}.cache_k_update"
    update_v.name = f"{tag}.cache_v_update"
    present_k = update_k.get_output(0)
    present_v = update_v.get_output(0)
    q_4d = _reshape_rows_to_heads(network, q, num_heads=num_heads, head_dim=head_dim)
    context_4d = add_explicit_masked_grouped_query_attention(
        network,
        q_4d,
        present_k,
        present_v,
        attention_masks,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        scale=float(1.0 / np.sqrt(head_dim)),
        tag=tag,
    )
    context = _reshape_heads_to_rows(network, context_4d, width=num_heads * head_dim)
    return {"context": context, "present_k": present_k, "present_v": present_v}


def _gate_attention(network, context, gate, *, num_heads, head_dim):
    gates = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
    gates_3d = network.add_shuffle(gates)
    gates_3d.reshape_dims = (1, num_heads, 1)
    context_3d = network.add_shuffle(context)
    context_3d.reshape_dims = (1, num_heads, head_dim)
    gated = network.add_elementwise(
        context_3d.get_output(0), gates_3d.get_output(0), trt.ElementWiseOperation.PROD
    ).get_output(0)
    return _reshape_heads_to_rows(network, gated, width=num_heads * head_dim)


def _add_conv_layer(
    network: trt.INetworkDefinition,
    hidden_state: trt.ITensor,
    conv_state: trt.ITensor,
    weights: WeightDict,
    *,
    prefix: str,
    config: DenseLfm3Config,
    storage_dtype: np.dtype,
    work_dtype: trt.DataType,
    quant_ctx: Lfm3QuantContext | None = None,
) -> tuple[trt.ITensor, trt.ITensor]:
    hidden = config.hidden_size
    projected = _matmul(
        network,
        hidden_state,
        weights[f"{prefix}.conv_in"],
        lhs_width=hidden,
        rhs_width=3 * hidden,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
        name=f"{prefix}.conv.in_proj",
        quant_ctx=quant_ctx,
        weight_name=f"{prefix}.conv_in",
    )
    projected = _bias(
        network,
        projected,
        weights.get(f"{prefix}.conv_in_bias"),
        width=3 * hidden,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
    )
    parts: list[trt.ITensor] = []
    for index in range(3):
        part = network.add_slice(projected, (0, index * hidden), (1, hidden), (1, 1))
        parts.append(part.get_output(0))
    b_gate, c_gate, x_value = parts
    bx = network.add_elementwise(b_gate, x_value, trt.ElementWiseOperation.PROD).get_output(0)
    bx_column = network.add_shuffle(bx)
    bx_column.reshape_dims = (hidden, 1)
    if config.conv_l_cache > 1:
        prior = network.add_slice(
            conv_state, (0, 1), (hidden, config.conv_l_cache - 1), (1, 1)
        ).get_output(0)
        updated = network.add_concatenation([prior, bx_column.get_output(0)])
        updated.axis = 1
        present_conv = updated.get_output(0)
    else:
        present_conv = bx_column.get_output(0)
    conv_weights = _work_constant(
        network,
        (hidden, config.conv_l_cache),
        weights[f"{prefix}.conv_weight"],
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
    )
    weighted = network.add_elementwise(
        _cast(network, present_conv, trt.float32),
        _cast(network, conv_weights, trt.float32),
        trt.ElementWiseOperation.PROD,
    ).get_output(0)
    convolved = network.add_reduce(weighted, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
    conv_row = network.add_shuffle(_cast(network, convolved, work_dtype))
    conv_row.reshape_dims = (1, hidden)
    conv_row_tensor = _bias(
        network,
        conv_row.get_output(0),
        weights.get(f"{prefix}.conv_bias"),
        width=hidden,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
    )
    gated = network.add_elementwise(
        c_gate, conv_row_tensor, trt.ElementWiseOperation.PROD
    ).get_output(0)
    output = _matmul(
        network,
        gated,
        weights[f"{prefix}.conv_out"],
        lhs_width=hidden,
        rhs_width=hidden,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
        name=f"{prefix}.conv.out_proj",
        quant_ctx=quant_ctx,
        weight_name=f"{prefix}.conv_out",
    )
    output = _bias(
        network,
        output,
        weights.get(f"{prefix}.conv_out_bias"),
        width=hidden,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
    )
    return (output, present_conv)


def _add_swiglu(
    network: trt.INetworkDefinition,
    tensor: trt.ITensor,
    weights: WeightDict,
    *,
    prefix: str,
    config: DenseLfm3Config,
    storage_dtype: np.dtype,
    work_dtype: trt.DataType,
    quant_ctx: Lfm3QuantContext | None = None,
) -> trt.ITensor:
    left = _matmul(
        network,
        tensor,
        weights[f"{prefix}.w1"],
        lhs_width=config.hidden_size,
        rhs_width=config.intermediate_size,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
        name=f"{prefix}.feed_forward.w1",
        quant_ctx=quant_ctx,
        weight_name=f"{prefix}.w1",
    )
    right = _matmul(
        network,
        tensor,
        weights[f"{prefix}.w3"],
        lhs_width=config.hidden_size,
        rhs_width=config.intermediate_size,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
        name=f"{prefix}.feed_forward.w3",
        quant_ctx=quant_ctx,
        weight_name=f"{prefix}.w3",
    )
    gated = network.add_elementwise(
        _silu(network, left), right, trt.ElementWiseOperation.PROD
    ).get_output(0)
    return _matmul(
        network,
        gated,
        weights[f"{prefix}.w2"],
        lhs_width=config.intermediate_size,
        rhs_width=config.hidden_size,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
        name=f"{prefix}.feed_forward.w2",
        quant_ctx=quant_ctx,
        weight_name=f"{prefix}.w2",
    )


def _mark_debug_output(network: trt.INetworkDefinition, tensor: trt.ITensor, name: str) -> None:
    output = network.add_identity(_cast(network, tensor, trt.float32)).get_output(0)
    output.name = name
    network.mark_output(output)


def _validate_mapped_metadata(config: DenseLfm3Config, weights: WeightDict) -> None:
    expected = {
        "_layer_types": list(config.layer_types),
        "_num_attention_layers": config.num_attention_layers,
        "_num_conv_layers": config.num_conv_layers,
        "_hidden_size": config.hidden_size,
        "_intermediate_size": config.intermediate_size,
        "_head_dim": config.head_dim,
        "_conv_l_cache": config.conv_l_cache,
    }
    for name, value in expected.items():
        if weights.get(name) != value:
            raise ValueError(
                f"mapped LFM3 metadata {name} must be {value!r}, got {weights.get(name)!r}"
            )


def build_lfm3_engine(
    config: object,
    weights: WeightDict,
    max_cache_length: int,
    *,
    precision: str = "bf16",
    verbose: bool = False,
    debug_layer_outputs: bool = False,
    quant_ctx: Lfm3QuantContext | None = None,
) -> bytes:
    """Build a static one-token LFM3 engine with native TensorRT KV updates."""
    cfg = validate_dense_lfm3_config(config)
    _validate_mapped_metadata(cfg, weights)
    if max_cache_length <= 0:
        raise ValueError("max_cache_length must be positive")
    if max_cache_length > cfg.max_position_embeddings:
        raise ValueError(
            f"max_cache_length exceeds LFM3 max_position_embeddings ({cfg.max_position_embeddings})"
        )
    storage_dtype, work_dtype = _precision_dtypes(precision)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 1
    builder_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    configure_fp8_build(builder_config, quant_ctx)
    token_id = network.add_input("token_id", trt.int32, (1,))
    position_id = network.add_input("position_id", trt.int32, (1,))
    cache_write_indices = network.add_input("cache_write_indices", trt.int32, (1,))
    key_value_lengths = network.add_input("key_value_lengths", trt.int32, (1,))
    attention_masks = {
        kind: add_active_prefix_causal_masks(
            network,
            token_id,
            cache_write_indices,
            key_value_lengths,
            max_cache_length,
            sliding_window=cfg.sliding_window if kind == "sliding_attention" else None,
        )
        for kind in set(cfg.layer_types)
        if kind != "conv"
    }
    cache_shape = (1, cfg.num_key_value_heads, max_cache_length, cfg.head_dim)
    cache_k_inputs: list[trt.ITensor] = []
    cache_v_inputs: list[trt.ITensor] = []
    for attention_index in range(cfg.num_attention_layers):
        cache_k_inputs.append(
            network.add_input(
                layer_tensor_name("cache_k", attention_index), work_dtype, cache_shape
            )
        )
        cache_v_inputs.append(
            network.add_input(
                layer_tensor_name("cache_v", attention_index), work_dtype, cache_shape
            )
        )
    conv_state_inputs: list[trt.ITensor] = []
    for conv_index in range(cfg.num_conv_layers):
        conv_state_inputs.append(
            network.add_input(
                layer_tensor_name("conv_state", conv_index),
                work_dtype,
                (cfg.hidden_size, cfg.conv_l_cache),
            )
        )
    embedding = _work_constant(
        network,
        (cfg.vocab_size, cfg.hidden_size),
        weights["embedding"],
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
    )
    hidden_state = network.add_gather(embedding, token_id, 0).get_output(0)
    hidden_state = _cast(network, hidden_state, work_dtype)
    rope_caches = {
        kind: _active_rope_cache(
            network,
            position_id,
            head_dim=cfg.head_dim,
            rotary_dim=cfg.rope_spec(kind)[0],
            rope_theta=cfg.rope_spec(kind)[1],
            work_dtype=work_dtype,
        )
        for kind in attention_masks
    }
    present_k_outputs: list[trt.ITensor] = []
    present_v_outputs: list[trt.ITensor] = []
    present_conv_outputs: list[trt.ITensor] = []
    attention_index = 0
    conv_index = 0
    for layer_index, layer_type in enumerate(cfg.layer_types):
        prefix = f"layer.{layer_index}"
        operator_input = _rms_norm(
            network,
            hidden_state,
            weights[f"{prefix}.operator_norm"],
            width=cfg.hidden_size,
            epsilon=cfg.norm_eps,
            output_dtype=work_dtype,
        )
        if layer_type == "conv":
            operator_output, present_conv = _add_conv_layer(
                network,
                operator_input,
                conv_state_inputs[conv_index],
                weights,
                prefix=prefix,
                config=cfg,
                storage_dtype=storage_dtype,
                work_dtype=work_dtype,
                quant_ctx=quant_ctx,
            )
            present_conv_outputs.append(present_conv)
            conv_index += 1
        else:
            cos_cache, sin_cache = rope_caches[layer_type]
            q = _matmul(
                network,
                operator_input,
                weights[f"{prefix}.w_q"],
                lhs_width=cfg.hidden_size,
                rhs_width=cfg.attention_size,
                storage_dtype=storage_dtype,
                work_dtype=work_dtype,
                name=f"{prefix}.self_attn.q_proj",
                quant_ctx=quant_ctx,
                weight_name=f"{prefix}.w_q",
            )
            k = _matmul(
                network,
                operator_input,
                weights[f"{prefix}.w_k"],
                lhs_width=cfg.hidden_size,
                rhs_width=cfg.kv_attention_size,
                storage_dtype=storage_dtype,
                work_dtype=work_dtype,
                name=f"{prefix}.self_attn.k_proj",
                quant_ctx=quant_ctx,
                weight_name=f"{prefix}.w_k",
            )
            v = _matmul(
                network,
                operator_input,
                weights[f"{prefix}.w_v"],
                lhs_width=cfg.hidden_size,
                rhs_width=cfg.kv_attention_size,
                storage_dtype=storage_dtype,
                work_dtype=work_dtype,
                name=f"{prefix}.self_attn.v_proj",
                quant_ctx=quant_ctx,
                weight_name=f"{prefix}.w_v",
            )
            q = _per_head_rms_norm(
                network,
                q,
                weights[f"{prefix}.q_norm"],
                num_heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
                epsilon=cfg.norm_eps,
                output_dtype=work_dtype,
            )
            k = _per_head_rms_norm(
                network,
                k,
                weights[f"{prefix}.k_norm"],
                num_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                epsilon=cfg.norm_eps,
                output_dtype=work_dtype,
            )
            q = _apply_rope(
                network,
                q,
                cos_cache,
                sin_cache,
                num_heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
            )
            k = _apply_rope(
                network,
                k,
                cos_cache,
                sin_cache,
                num_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
            )
            native = add_native_kv_attention(
                network,
                q,
                k,
                v,
                cache_k_inputs[attention_index],
                cache_v_inputs[attention_index],
                cache_write_indices,
                attention_masks[layer_type],
                num_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                work_dtype=work_dtype,
                tag=f"{prefix}.self_attn",
            )
            gate = _matmul(
                network,
                operator_input,
                weights[f"{prefix}.w_gate"],
                lhs_width=cfg.hidden_size,
                rhs_width=cfg.num_attention_heads,
                storage_dtype=storage_dtype,
                work_dtype=work_dtype,
                name=f"{prefix}.self_attn.gate_proj",
            )
            context = _gate_attention(
                network,
                native["context"],
                gate,
                num_heads=cfg.num_attention_heads,
                head_dim=cfg.head_dim,
            )
            operator_output = _matmul(
                network,
                context,
                weights[f"{prefix}.w_o"],
                lhs_width=cfg.attention_size,
                rhs_width=cfg.hidden_size,
                storage_dtype=storage_dtype,
                work_dtype=work_dtype,
                name=f"{prefix}.self_attn.out_proj",
                quant_ctx=quant_ctx,
                weight_name=f"{prefix}.w_o",
            )
            present_k_outputs.append(native["present_k"])
            present_v_outputs.append(native["present_v"])
            attention_index += 1
        if cfg.use_sandwich_norm:
            operator_output = _rms_norm(
                network,
                operator_output,
                weights[f"{prefix}.post_operator_norm"],
                width=cfg.hidden_size,
                epsilon=cfg.norm_eps,
                output_dtype=work_dtype,
            )
        hidden_state = network.add_elementwise(
            hidden_state, operator_output, trt.ElementWiseOperation.SUM
        ).get_output(0)
        ffn_input = _rms_norm(
            network,
            hidden_state,
            weights[f"{prefix}.ffn_norm"],
            width=cfg.hidden_size,
            epsilon=cfg.norm_eps,
            output_dtype=work_dtype,
        )
        ffn_output = _add_swiglu(
            network,
            ffn_input,
            weights,
            prefix=prefix,
            config=cfg,
            storage_dtype=storage_dtype,
            work_dtype=work_dtype,
            quant_ctx=quant_ctx,
        )
        if cfg.use_sandwich_norm:
            ffn_output = _rms_norm(
                network,
                ffn_output,
                weights[f"{prefix}.post_ffn_norm"],
                width=cfg.hidden_size,
                epsilon=cfg.norm_eps,
                output_dtype=work_dtype,
            )
        hidden_state = network.add_elementwise(
            hidden_state, ffn_output, trt.ElementWiseOperation.SUM
        ).get_output(0)
        if debug_layer_outputs:
            _mark_debug_output(network, hidden_state, f"debug_hidden_{layer_index}")
    if attention_index != cfg.num_attention_layers or conv_index != cfg.num_conv_layers:
        raise RuntimeError("LFM3 layer/state counters did not consume every input")
    hidden_state = _rms_norm(
        network,
        hidden_state,
        weights["final_norm"],
        width=cfg.hidden_size,
        epsilon=cfg.norm_eps,
        output_dtype=work_dtype,
    )
    logits = _matmul(
        network,
        hidden_state,
        weights["w_lm_head"],
        lhs_width=cfg.hidden_size,
        rhs_width=cfg.vocab_size,
        storage_dtype=storage_dtype,
        work_dtype=work_dtype,
        name="lm_head",
    )
    logits = _cast(network, logits, trt.float32)
    logits.name = "logits"
    network.mark_output(logits)
    for index, tensor in enumerate(present_k_outputs):
        tensor.name = layer_tensor_name("present_k", index)
        network.mark_output(tensor)
    for index, tensor in enumerate(present_v_outputs):
        tensor.name = layer_tensor_name("present_v", index)
        network.mark_output(tensor)
    for index, tensor in enumerate(present_conv_outputs):
        tensor.name = layer_tensor_name("present_conv", index)
        network.mark_output(tensor)
    if verbose:
        print(
            f"[trtmc build] Building LFM3 native hybrid engine (layers={cfg.num_hidden_layers}, conv={cfg.num_conv_layers}, attention={cfg.num_attention_layers}, hidden={cfg.hidden_size}, cache={max_cache_length}, precision={precision}, fp8_projections={0 if quant_ctx is None else len(quant_ctx.scales)}) ...",
            file=sys.stderr,
        )
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build the LFM3 engine")
    return bytes(plan)


_BUNDLE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.model",
)


def _load_config(model_dir: Path) -> SimpleNamespace:
    config_path = model_dir / "config.json"
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"LFM3 checkpoint is missing {config_path}") from error
    if not isinstance(raw, dict):
        raise ValueError("LFM3 config.json must contain one JSON object")
    return SimpleNamespace(raw=raw)


def _runtime_config(model_dir: Path, resolved: DenseLfm3Config, **updates) -> dict:
    runtime = dict(resolved.bundle_overrides())
    runtime.update(
        {
            "vocab_size": resolved.vocab_size,
            "bos_token_id": resolved.bos_token_id,
            "eos_token_id": resolved.eos_token_id,
            "pad_token_id": resolved.pad_token_id,
        }
    )
    generation_path = model_dir / "generation_config.json"
    if generation_path.is_file():
        generation = json.loads(generation_path.read_text(encoding="utf-8"))
        if not isinstance(generation, dict):
            raise ValueError("generation_config.json must contain one JSON object")
        if "eos_token_id" in generation:
            eos = generation["eos_token_id"]
            values = [eos] if type(eos) is int else eos
            if (
                not isinstance(values, list)
                or not values
                or any(
                    type(value) is not int or not 0 <= value < resolved.vocab_size
                    for value in values
                )
            ):
                raise ValueError("generation_config.json has invalid eos_token_id")
            runtime["eos_token_id"] = eos
    runtime.update(updates)
    return runtime


def _positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def build(request: "LFM3BuildRequest", writer: "BundleWriter") -> None:
    """Build one dense LFM3 bundle without shared model orchestration."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("lfm3 does not support dynamic_kv_cache")
    if request.image_height is not None:
        raise NotImplementedError("lfm3 does not support image_height")
    if request.image_width is not None:
        raise NotImplementedError("lfm3 does not support image_width")
    if request.video_num_frames is not None:
        raise NotImplementedError("lfm3 does not support video_num_frames")
    if request.max_batch_size != 1:
        raise NotImplementedError("lfm3 does not support max_batch_size")
    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")
    if request.task != "text_continuation":
        raise ValueError("lfm3 supports only task=text_continuation")
    model_dir = Path(request.model_dir)
    config = _load_config(model_dir)
    resolved = validate_dense_lfm3_config(config)
    precision = str(request.precision).lower()
    if precision not in {"fp16", "bf16"}:
        raise ValueError("dense LFM3 supports only fp16 and bf16 builds")
    max_cache_length = _positive_int(
        resolved.default_cache_length
        if request.max_sequence_length is None
        else request.max_sequence_length,
        "max_sequence_length",
    )
    if max_cache_length > resolved.max_position_embeddings:
        raise ValueError(
            f"max_cache_length exceeds the checkpoint context capacity: {max_cache_length} > {resolved.max_position_embeddings}"
        )
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("dense LFM3 does not support tensor-parallel builds")
    if request.quantization not in {None, "none", "fp8"}:
        raise NotImplementedError(
            f"dense LFM3 does not support quantization={request.quantization!r}"
        )
    if request.fp32_layers:
        raise NotImplementedError("dense LFM3 does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("dense LFM3 does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lfm3 does not support max_prefill_tokens")
    from .edge_llm.builder import try_build

    if try_build(request, writer, model_dir, max_cache_length):
        return
    weights = load_lfm3_weights(str(model_dir), config, precision=precision)
    quant_ctx = calibrate_lfm3_fp8(resolved, weights) if request.quantization == "fp8" else None
    plan = build_lfm3_engine(
        config,
        weights,
        max_cache_length,
        precision=precision,
        verbose=bool(request.verbose),
        debug_layer_outputs=False,
        quant_ctx=quant_ctx,
    )
    runtime_config = _runtime_config(
        model_dir,
        resolved,
        precision=precision,
        max_cache_length=max_cache_length,
        decoder_engine_layout="single",
    )
    writer.set_header(family="lfm3", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json("runtime.json", runtime_config)
    for filename in _BUNDLE_FILES:
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
