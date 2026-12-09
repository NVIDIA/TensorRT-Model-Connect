# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SAM3 CLIP text encoder TensorRT builder.

SAM3 image PCS uses text prompts.  This builder covers the model-card text
prompt branch by compiling the CLIP text tower and its SAM3 projection into a
TensorRT plan.  The vision, DETR, and mask-decoder engines are separate work.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np

import tensorrt as trt

from . import graph_ops
from .quantization import configure_fp8_build
from .timing_cache import build_sam3_serialized_network

if TYPE_CHECKING:
    from .checkpoint_mapper import WeightDict


def _trt():
    return trt


def _timing_cache_graph_profile(
    *,
    hidden_size: int,
    projected_size: int,
    num_heads: int,
    intermediate_size: int,
    num_layers: int,
    vocab_size: int,
    max_seq_len: int,
    eps: float,
    precision: str,
    hidden_act: str,
    has_text_projection_bias: bool,
) -> dict[str, object]:
    return {
        "eps": eps,
        "has_text_projection_bias": has_text_projection_bias,
        "hidden_act": hidden_act,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "max_seq_len": max_seq_len,
        "network_definition": "strongly_typed",
        "num_heads": num_heads,
        "num_layers": num_layers,
        "precision": precision,
        "projected_size": projected_size,
        "vocab_size": vocab_size,
        "workspace_bytes": 4 << 30,
    }


def build_sam3_text_encoder_engine(
    weights: "WeightDict",
    *,
    hidden_size: int,
    projected_size: int,
    num_heads: int,
    intermediate_size: int,
    num_layers: int,
    vocab_size: int,
    max_seq_len: int,
    eps: float,
    precision: str = "fp32",
    hidden_act: str = "gelu",
    verbose: bool = False,
    quant_ctx=None,
) -> bytes:
    """Build the SAM3 text-prompt encoder plan with TensorRT APIs.

    ``quant_ctx`` (FP8 self-quantization, see ``quantization.py``) routes the attention and MLP
    projections of the text blocks through Q/DQ in fp16 islands; the rest is unchanged.
    """
    trt = _trt()
    head_dim = hidden_size // num_heads
    work_np_dtype = np.float16 if precision == "fp16" else np.float32
    work_trt_dtype = trt.float16 if precision == "fp16" else trt.float32

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    configure_fp8_build(config, quant_ctx)

    def linear(activation, module, weight_name, width_in, width_out, part=0, shared=None):
        """One projection: FP8 Q/DQ GEMM when the context quantizes ``module``, else as default."""
        if quant_ctx is not None and quant_ctx.should_quantize(module):
            dequantized = shared
            if dequantized is None:
                dequantized = quant_ctx.quantize_input(network, activation, module)
            return quant_ctx.matmul(network, dequantized, module, part, activation.dtype)
        return graph_ops.add_matmul_rhs_constant(
            network, activation, width_in, width_out, weights[weight_name]
        )

    input_ids = network.add_input("input_ids", trt.int32, (max_seq_len,))
    attention_mask = network.add_input("attention_mask", trt.int32, (max_seq_len,))

    tok_embed_w = weights["text_model.embeddings.token_embedding.weight"]
    pos_embed_w = weights["text_model.embeddings.position_embedding.weight"]

    tok_const = graph_ops.add_constant(
        network, tok_embed_w.shape, tok_embed_w, dtype=work_np_dtype)
    tok_gather = network.add_gather(tok_const, input_ids, axis=0)
    hidden = tok_gather.get_output(0)

    pos_ids_np = np.arange(max_seq_len, dtype=np.int32)
    pos_ids = network.add_constant(
        (max_seq_len,), trt.Weights(np.ascontiguousarray(pos_ids_np))).get_output(0)
    pos_const = graph_ops.add_constant(
        network, pos_embed_w.shape, pos_embed_w, dtype=work_np_dtype)
    pos_gather = network.add_gather(pos_const, pos_ids, axis=0)
    hidden = network.add_elementwise(
        hidden, pos_gather.get_output(0), trt.ElementWiseOperation.SUM).get_output(0)

    mask_min = -1e4 if precision == "fp16" else -1e9
    causal_np = np.full(
        (max_seq_len, max_seq_len), mask_min, dtype=work_np_dtype)
    for i in range(max_seq_len):
        causal_np[i, : i + 1] = 0.0
    causal_const = graph_ops.add_constant(
        network, (1, 1, max_seq_len, max_seq_len), causal_np[None, None],
        dtype=work_np_dtype)
    mask_float = network.add_cast(attention_mask, work_trt_dtype).get_output(0)
    valid_ones = graph_ops.add_constant(
        network, (max_seq_len,), np.ones((max_seq_len,), dtype=work_np_dtype),
        dtype=work_np_dtype)
    invalid_mask = network.add_elementwise(
        valid_ones, mask_float, trt.ElementWiseOperation.SUB).get_output(0)
    invalid_mask_4d = network.add_shuffle(invalid_mask)
    invalid_mask_4d.reshape_dims = (1, 1, 1, max_seq_len)
    mask_penalty = graph_ops.add_constant(
        network, (1, 1, 1, 1), np.array([mask_min], dtype=work_np_dtype),
        dtype=work_np_dtype)
    padding_bias = network.add_elementwise(
        invalid_mask_4d.get_output(0), mask_penalty, trt.ElementWiseOperation.PROD)
    attention_bias = network.add_elementwise(
        causal_const, padding_bias.get_output(0), trt.ElementWiseOperation.SUM).get_output(0)

    for layer_idx in range(num_layers):
        prefix = f"text_model.encoder.layers.{layer_idx}"

        normed = graph_ops.add_layer_norm_native(
            network,
            hidden,
            hidden_size,
            weights[f"{prefix}.layer_norm1.weight"],
            weights[f"{prefix}.layer_norm1.bias"],
            eps,
        )

        qkv_module = f"{prefix}.self_attn.qkv"
        qkv_input = None
        if quant_ctx is not None and quant_ctx.should_quantize(qkv_module):
            # One Quantize/Dequantize pair on the layer-norm output feeds q, k and v.
            qkv_input = quant_ctx.quantize_input(network, normed, qkv_module)
        q, k, v = (
            graph_ops.add_bias_sum(
                network,
                linear(
                    normed, qkv_module, f"{prefix}.self_attn.{name}_proj.weight",
                    hidden_size, hidden_size, part, qkv_input),
                hidden_size, weights[f"{prefix}.self_attn.{name}_proj.bias"])
            for part, name in enumerate(("q", "k", "v"))
        )

        context = graph_ops.add_attention_from_rows(
            network,
            q,
            k,
            v,
            num_heads=num_heads,
            head_dim=head_dim,
            q_seq=max_seq_len,
            kv_seq=max_seq_len,
            mask=attention_bias,
        )

        attn_out = linear(
            context, f"{prefix}.self_attn.out_proj",
            f"{prefix}.self_attn.out_proj.weight", hidden_size, hidden_size)
        attn_out = graph_ops.add_bias_sum(
            network, attn_out, hidden_size,
            weights[f"{prefix}.self_attn.out_proj.bias"])
        hidden = network.add_elementwise(
            hidden, attn_out, trt.ElementWiseOperation.SUM).get_output(0)

        normed2 = graph_ops.add_layer_norm_native(
            network,
            hidden,
            hidden_size,
            weights[f"{prefix}.layer_norm2.weight"],
            weights[f"{prefix}.layer_norm2.bias"],
            eps,
        )
        fc1 = linear(
            normed2, f"{prefix}.mlp.fc1", f"{prefix}.mlp.fc1.weight",
            hidden_size, intermediate_size)
        fc1 = graph_ops.add_bias_sum(
            network, fc1, intermediate_size, weights[f"{prefix}.mlp.fc1.bias"])
        if hidden_act == "quick_gelu":
            coeff = graph_ops.add_constant(
                network, (1, 1), np.array([1.702], dtype=work_np_dtype),
                dtype=work_np_dtype)
            scaled = network.add_elementwise(fc1, coeff, trt.ElementWiseOperation.PROD)
            sigmoid = network.add_activation(scaled.get_output(0), trt.ActivationType.SIGMOID)
            activated = network.add_elementwise(
                fc1, sigmoid.get_output(0), trt.ElementWiseOperation.PROD).get_output(0)
        else:
            activated = graph_ops.add_gelu_new(network, fc1)

        fc2 = linear(
            activated, f"{prefix}.mlp.fc2", f"{prefix}.mlp.fc2.weight",
            intermediate_size, hidden_size)
        fc2 = graph_ops.add_bias_sum(
            network, fc2, hidden_size, weights[f"{prefix}.mlp.fc2.bias"])
        hidden = network.add_elementwise(
            hidden, fc2, trt.ElementWiseOperation.SUM).get_output(0)

    hidden = graph_ops.add_layer_norm_native(
        network,
        hidden,
        hidden_size,
        weights["text_model.final_layer_norm.weight"],
        weights["text_model.final_layer_norm.bias"],
        eps,
    )

    projection = graph_ops.add_matmul_rhs_constant(
        network,
        hidden,
        hidden_size,
        projected_size,
        weights["text_projection.weight"],
    )
    if "text_projection.bias" in weights:
        projection = graph_ops.add_bias_sum(
            network, projection, projected_size, weights["text_projection.bias"])

    projected = network.add_cast(projection, trt.float32).get_output(0)
    projected.name = "sam3_text_features"
    network.mark_output(projected)

    hidden_out = network.add_cast(hidden, trt.float32).get_output(0)
    hidden_out.name = "sam3_text_hidden_states"
    network.mark_output(hidden_out)

    if verbose:
        print(
            f"[sam3-text-builder] Building TRT engine "
            f"(hidden={hidden_size}, projected={projected_size}, "
            f"layers={num_layers}, seq={max_seq_len}) ...",
            file=sys.stderr,
        )
    plan = build_sam3_serialized_network(
        builder,
        network,
        config,
        engine_kind="text-encoder",
        graph_profile=_timing_cache_graph_profile(
            hidden_size=hidden_size,
            projected_size=projected_size,
            num_heads=num_heads,
            intermediate_size=intermediate_size,
            num_layers=num_layers,
            vocab_size=vocab_size,
            max_seq_len=max_seq_len,
            eps=eps,
            precision=precision,
            hidden_act=hidden_act,
            has_text_projection_bias="text_projection.bias" in weights,
        ),
    )
    if plan is None:
        raise RuntimeError("TRT engine serialization failed for SAM3 text encoder")
    return bytes(plan)
