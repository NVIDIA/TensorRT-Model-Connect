# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT builder for the MiniCPM5 MoE text-generation family."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import sys
from pathlib import Path

import numpy as np
import tensorrt as trt

from .config import ModelConfig
from .parallel import ParallelConfig
from .checkpoint_mapper import (
    WeightDict,
    _open_safetensors,
    _load_tensor,
    _has_tensor,
    _target_np_dtype,
    _transpose_2d,
)
from . import graph_ops
from . import graph_blocks
from .parallel import normalize_parallel_config
from .default_decoder import _apply_norm, _mark_debug_output


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


# Prefill is chunked because the expert graph evaluates every routed expert.
PREFILL_OPT_TOKENS = 64
PREFILL_MAX_TOKENS = 128


def _shape_only(rows: int, cols: int, dtype) -> np.ndarray:
    """A read-only ``[rows, cols]`` view with no backing memory.

    Stands in for a weight whose real bytes come from the quantization context.
    """
    return np.broadcast_to(np.zeros((), dtype=dtype), (rows, cols))


def _split_q_gate_projection(
    raw_weight: np.ndarray,
    *,
    num_heads: int,
    head_dim: int,
    precision: str,
) -> tuple[np.ndarray, np.ndarray]:
    expected_rows = 2 * num_heads * head_dim
    if raw_weight.ndim != 2 or raw_weight.shape[0] != expected_rows:
        raise ValueError(
            f"gated q_proj must have shape ({expected_rows}, hidden_size), got {raw_weight.shape}"
        )
    per_head = raw_weight.reshape(num_heads, 2, head_dim, raw_weight.shape[1])
    q = per_head[:, 0].reshape(num_heads * head_dim, raw_weight.shape[1]).T
    gate = per_head[:, 1].reshape(num_heads * head_dim, raw_weight.shape[1]).T
    dtype = _target_np_dtype(precision)
    return np.ascontiguousarray(q, dtype=dtype), np.ascontiguousarray(gate, dtype=dtype)


class _MiniCPM5MoeModel:
    def load_weights(
        self,
        model_dir: str,
        config: ModelConfig,
        *,
        precision: str = "fp32",
        quant_ctx=None,
    ) -> WeightDict:
        model_dir_path = Path(model_dir)
        readers = _open_safetensors(model_dir_path)
        weight_dtype = _target_np_dtype(precision)

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        raw = config.raw
        num_experts = raw.get("n_routed_experts", raw.get("num_experts", 128))
        num_experts_per_tok = raw.get("num_experts_per_tok", 8)
        moe_intermediate_size = raw.get("moe_intermediate_size", 2560)
        shared_expert_intermediate_size = raw.get("shared_expert_intermediate_size", 0)
        dense_intermediate_size = config.intermediate_size
        mlp_only_layers = set(raw.get("mlp_only_layers", []))
        mlp_only_layers.update(range(int(raw.get("first_k_dense_replace", 0))))
        layer_types = raw.get("mlp_layer_types")
        if layer_types is not None:
            if not isinstance(layer_types, list) or len(layer_types) != num_layers:
                raise ValueError("mlp_layer_types must have one entry per decoder layer")
            mlp_only_layers.update(
                index for index, layer_type in enumerate(layer_types) if layer_type == "dense"
            )

        if int(raw.get("n_group", 1)) != 1 or int(raw.get("topk_group", 1)) != 1:
            raise NotImplementedError("MiniCPM5-MoE currently supports one routing group")
        if not raw.get("norm_topk_prob", True):
            raise NotImplementedError("MiniCPM5-MoE requires normalized top-k routing weights")
        if "n_routed_experts" in raw and int(raw.get("n_shared_experts", 0)) != 1:
            raise NotImplementedError("MiniCPM5-MoE currently requires one shared expert")
        if num_experts_per_tok < 1 or num_experts_per_tok > num_experts:
            raise ValueError("num_experts_per_tok must be between 1 and n_routed_experts")
        if "routed_scaling_factor" not in raw:
            raise ValueError("MiniCPM5-MoE config is missing routed_scaling_factor")
        routed_scaling_factor = float(raw["routed_scaling_factor"])
        if not np.isfinite(routed_scaling_factor) or routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be finite and positive")

        # Detect shared weights on the first routed layer; MiniCPM5's layer 0 is dense.
        first_moe_layer = next(
            (index for index in range(num_layers) if index not in mlp_only_layers), None
        )
        shared_expert_prefix = (
            f"model.layers.{first_moe_layer}.mlp.shared_experts"
            if first_moe_layer is not None
            else ""
        )
        has_shared_expert = bool(shared_expert_prefix) and _has_tensor(
            readers, f"{shared_expert_prefix}.gate_proj.weight"
        )
        if "n_routed_experts" in raw and not has_shared_expert:
            raise ValueError("MiniCPM5-MoE checkpoint is missing its shared expert weights")
        if has_shared_expert and shared_expert_intermediate_size == 0:
            shared_expert_intermediate_size = _load_tensor(
                readers, f"{shared_expert_prefix}.gate_proj.weight"
            ).shape[0]

        weights = WeightDict()

        # Embedding
        embedding = _load_tensor(readers, "model.embed_tokens.weight")
        assert embedding.shape == (vocab, hidden), (
            f"Embedding shape {embedding.shape} != ({vocab}, {hidden})"
        )
        weights["embedding"] = embedding.astype(weight_dtype)

        attention_size = 0

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            hf_prefix = f"model.layers.{layer_idx}"

            # RMSNorm weights (no biases)
            input_norm = _load_tensor(readers, f"{hf_prefix}.input_layernorm.weight")
            weights[f"{prefix}.input_norm"] = input_norm.astype(np.float32)

            post_norm = _load_tensor(readers, f"{hf_prefix}.post_attention_layernorm.weight")
            weights[f"{prefix}.post_attn_norm"] = post_norm.astype(np.float32)

            # Q/K/V/O projections (separate, no biases)
            for stem, hf_stem in (
                ("w_q", "q_proj"),
                ("w_k", "k_proj"),
                ("w_v", "v_proj"),
                ("w_o", "o_proj"),
            ):
                name = f"{prefix}.{stem}"
                raw_weight = _load_tensor(readers, f"{hf_prefix}.self_attn.{hf_stem}.weight")
                if stem == "w_q":
                    q_weight, q_gate_weight = _split_q_gate_projection(
                        raw_weight,
                        num_heads=num_heads,
                        head_dim=int(raw.get("head_dim", hidden // num_heads)),
                        precision=precision,
                    )
                    weights[name] = q_weight
                    weights[f"{prefix}.w_q_gate"] = q_gate_weight
                    del raw_weight
                    continue
                if quant_ctx is not None and quant_ctx.should_quantize(name):
                    # The engine reads the packed bytes from quant_ctx; only the
                    # [in, out] shape is needed here.
                    entry = quant_ctx.scales[name]
                    weights[name] = _shape_only(entry.in_features, entry.out_features, weight_dtype)
                else:
                    weights[name] = _transpose_2d(raw_weight, hf_stem, precision=precision)
                del raw_weight

            if attention_size == 0:
                attention_size = weights[f"{prefix}.w_q"].shape[1]

            # The pinned MiniCPM5 checkpoint has no Q/K RMSNorm weights.
            q_norm_key = f"{hf_prefix}.self_attn.q_norm.weight"
            if _has_tensor(readers, q_norm_key):
                qn = _load_tensor(readers, q_norm_key).astype(np.float32)
                weights[f"{prefix}.q_norm"] = np.tile(qn, num_heads)
            k_norm_key = f"{hf_prefix}.self_attn.k_norm.weight"
            if _has_tensor(readers, k_norm_key):
                kn = _load_tensor(readers, k_norm_key).astype(np.float32)
                weights[f"{prefix}.k_norm"] = np.tile(kn, num_kv_heads)

            is_dense = layer_idx in mlp_only_layers

            if is_dense:
                # Dense SwiGLU MLP
                gate_raw = _load_tensor(readers, f"{hf_prefix}.mlp.gate_proj.weight")
                up_raw = _load_tensor(readers, f"{hf_prefix}.mlp.up_proj.weight")
                down_raw = _load_tensor(readers, f"{hf_prefix}.mlp.down_proj.weight")

                weights[f"{prefix}.w_gate"] = _transpose_2d(
                    gate_raw, "gate_proj", precision=precision
                )
                weights[f"{prefix}.w_up"] = _transpose_2d(up_raw, "up_proj", precision=precision)
                weights[f"{prefix}.w_down"] = _transpose_2d(
                    down_raw, "down_proj", precision=precision
                )
                del gate_raw, up_raw, down_raw
            else:
                # MoE layer: router + per-expert + shared expert
                router_raw = _load_tensor(readers, f"{hf_prefix}.mlp.gate.weight")
                weights[f"{prefix}.router"] = _transpose_2d(router_raw, "router", precision="fp32")
                del router_raw
                correction_key = f"{hf_prefix}.mlp.gate.e_score_correction_bias"
                if _has_tensor(readers, correction_key):
                    correction = _load_tensor(readers, correction_key).astype(np.float32)
                    if correction.shape != (num_experts,):
                        raise ValueError(
                            f"{correction_key} has shape {correction.shape}, expected ({num_experts},)"
                        )
                    weights[f"{prefix}.router_score_correction"] = correction
                elif "n_routed_experts" in raw:
                    raise ValueError(f"MiniCPM5-MoE checkpoint is missing {correction_key}")

                # Pack expert weights per layer so the TRT graph can use a
                # handful of batched matmuls instead of one branch per expert.
                # Quantized experts are stacked in quant_ctx instead.
                if quant_ctx is None or not quant_ctx.should_quantize(f"{prefix}.experts.w_gate"):
                    expert_w_gate = np.empty(
                        (num_experts, hidden, moe_intermediate_size),
                        dtype=weight_dtype,
                    )
                    expert_w_up = np.empty(
                        (num_experts, hidden, moe_intermediate_size),
                        dtype=weight_dtype,
                    )
                    expert_w_down = np.empty(
                        (num_experts, moe_intermediate_size, hidden),
                        dtype=weight_dtype,
                    )

                    for e in range(num_experts):
                        exp_hf = f"{hf_prefix}.mlp.experts.{e}"
                        gate_raw = _load_tensor(readers, f"{exp_hf}.gate_proj.weight")
                        up_raw = _load_tensor(readers, f"{exp_hf}.up_proj.weight")
                        down_raw = _load_tensor(readers, f"{exp_hf}.down_proj.weight")

                        expert_w_gate[e] = _transpose_2d(
                            gate_raw, f"expert_{e}_gate", precision=precision
                        )
                        expert_w_up[e] = _transpose_2d(
                            up_raw, f"expert_{e}_up", precision=precision
                        )
                        expert_w_down[e] = _transpose_2d(
                            down_raw, f"expert_{e}_down", precision=precision
                        )
                        del gate_raw, up_raw, down_raw

                    weights[f"{prefix}.experts.w_gate"] = expert_w_gate
                    weights[f"{prefix}.experts.w_up"] = expert_w_up
                    weights[f"{prefix}.experts.w_down"] = expert_w_down

                # Shared expert weights
                if has_shared_expert:
                    shared_hf = f"{hf_prefix}.mlp.shared_experts"
                    s_gate_raw = _load_tensor(readers, f"{shared_hf}.gate_proj.weight")
                    s_up_raw = _load_tensor(readers, f"{shared_hf}.up_proj.weight")
                    s_down_raw = _load_tensor(readers, f"{shared_hf}.down_proj.weight")

                    weights[f"{prefix}.shared_expert.w_gate"] = _transpose_2d(
                        s_gate_raw, "shared_gate", precision=precision
                    )
                    weights[f"{prefix}.shared_expert.w_up"] = _transpose_2d(
                        s_up_raw, "shared_up", precision=precision
                    )
                    weights[f"{prefix}.shared_expert.w_down"] = _transpose_2d(
                        s_down_raw, "shared_down", precision=precision
                    )
                    del s_gate_raw, s_up_raw, s_down_raw

        # Final norm
        final_norm_key = "model.norm.weight"
        if _has_tensor(readers, final_norm_key):
            weights["final_norm"] = _load_tensor(readers, final_norm_key).astype(np.float32)
        else:
            weights["final_norm"] = np.ones(hidden, dtype=np.float32)

        # LM head
        lm_head_key = "lm_head.weight"
        if _has_tensor(readers, lm_head_key):
            weights["w_out"] = _transpose_2d(
                _load_tensor(readers, lm_head_key), "lm_head", precision=precision
            )
        else:
            weights["w_out"] = _transpose_2d(
                embedding.copy(), "embedding_tied", precision=precision
            )

        # Metadata for engine builder
        weights["_attention_size"] = attention_size  # type: ignore[assignment]
        weights["_num_experts"] = num_experts  # type: ignore[assignment]
        weights["_num_experts_per_tok"] = num_experts_per_tok  # type: ignore[assignment]
        weights["_moe_intermediate_size"] = moe_intermediate_size  # type: ignore[assignment]
        weights["_shared_expert_intermediate_size"] = shared_expert_intermediate_size  # type: ignore[assignment]
        weights["_dense_intermediate_size"] = dense_intermediate_size  # type: ignore[assignment]
        weights["_mlp_only_layers"] = sorted(mlp_only_layers)  # type: ignore[assignment]
        weights["_has_shared_expert"] = has_shared_expert  # type: ignore[assignment]
        weights["_routed_scaling_factor"] = routed_scaling_factor  # type: ignore[assignment]

        return weights

    def build_engine(
        self,
        config: ModelConfig,
        weights: WeightDict,
        max_cache_length: int,
        *,
        precision: str = "fp32",
        quant_ctx=None,
        verbose: bool = False,
        debug_layer_outputs: bool = False,
        parallel_config=None,
        dual_profile: bool = False,
    ) -> bytes:
        """Build the decoder engine.

        ``dual_profile`` builds one engine with a prefill profile (``1..chunk``
        query rows) and a single-row decode profile; otherwise every launch
        takes exactly one token.
        """
        parallel = normalize_parallel_config(parallel_config)
        if parallel.enabled:
            raise NotImplementedError("MiniCPM5-MoE currently supports tensor_parallel_size=1")

        attention_size: int = weights.get("_attention_size", config.attention_size)
        num_experts: int = weights["_num_experts"]
        moe_intermediate: int = weights["_moe_intermediate_size"]
        shared_expert_intermediate: int = weights["_shared_expert_intermediate_size"]
        dense_intermediate: int = weights["_dense_intermediate_size"]
        top_k: int = weights["_num_experts_per_tok"]
        routed_scaling_factor: float = weights["_routed_scaling_factor"]
        mlp_only_layers: list[int] = weights.get("_mlp_only_layers", [])
        mlp_only_set = set(mlp_only_layers)
        has_shared_expert: bool = weights.get("_has_shared_expert", True)

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = attention_size // num_heads
        kv_attention_size = graph_blocks.infer_kv_attention_size(
            weights, num_kv_heads=num_kv_heads, head_dim=head_dim
        )
        attention_window = max_cache_length + 1
        if dual_profile and quant_ctx is not None:
            raise NotImplementedError("dual_profile does not support quantized MiniCPM5-MoE builds")
        rows = None if dual_profile else 1
        max_prefill = min(PREFILL_MAX_TOKENS, max_cache_length)
        opt_prefill = min(PREFILL_OPT_TOKENS, max_prefill)

        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        trt_config = builder.create_builder_config()
        trt_config.builder_optimization_level = 1
        if quant_ctx is not None:
            # Lets the engine inspector show which kernels the quantized matmuls use.
            trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

        if precision == "fp16":
            work_np_dtype = np.float16
            work_trt_dtype = trt.float16
        elif precision == "bf16":
            work_np_dtype = np.float16
            work_trt_dtype = trt.bfloat16
        else:
            work_np_dtype = np.float32
            work_trt_dtype = trt.float32

        # -----------------------------------------------------------
        # Inputs
        # -----------------------------------------------------------
        if dual_profile:
            token_id = network.add_input("token_id", trt.int32, (-1,))
            position_id = network.add_input("position_id", trt.int32, (-1,))
            attention_mask = network.add_input("attention_mask", trt.float32, (-1, -1))
            # Profile 0 prefills 1..max_prefill rows; profile 1 decodes one row.
            for opt_rows, max_rows, min_rows in (
                (opt_prefill, max_prefill, 1),
                (1, 1, 1),
            ):
                profile = builder.create_optimization_profile()
                for name in ("token_id", "position_id"):
                    profile.set_shape(name, (min_rows,), (opt_rows,), (max_rows,))
                profile.set_shape(
                    "attention_mask",
                    (min_rows, max_cache_length + min_rows),
                    (opt_rows, max_cache_length + opt_rows),
                    (max_rows, max_cache_length + max_rows),
                )
                trt_config.add_optimization_profile(profile)
        else:
            token_id = network.add_input("token_id", trt.int32, (1,))
            position_id = network.add_input("position_id", trt.int32, (1,))
            attention_mask = network.add_input("attention_mask", trt.float32, (1, attention_window))

        cache_k_inputs = []
        cache_v_inputs = []
        for i in range(num_layers):
            ck = network.add_input(
                graph_ops.layer_tensor_name("cache_k", i),
                work_trt_dtype,
                (max_cache_length, kv_attention_size),
            )
            cv = network.add_input(
                graph_ops.layer_tensor_name("cache_v", i),
                work_trt_dtype,
                (max_cache_length, kv_attention_size),
            )
            cache_k_inputs.append(ck)
            cache_v_inputs.append(cv)

        if work_trt_dtype != trt.float32:
            attention_mask = network.add_cast(attention_mask, work_trt_dtype).get_output(0)

        # -----------------------------------------------------------
        # Shared constants
        # -----------------------------------------------------------
        embedding_table = graph_ops.add_constant(
            network, (vocab, hidden), weights["embedding"], dtype=work_np_dtype
        )

        graph_ops.validate_native_rope_dim(head_dim, field_name="head_dim")
        cos_half_np = graph_ops.make_rope_table_half_dim(
            attention_window, head_dim, config.rope_theta, True
        )
        sin_half_np = graph_ops.make_rope_table_half_dim(
            attention_window, head_dim, config.rope_theta, False
        )
        cos_half_tensor = graph_ops.add_constant(
            network, cos_half_np.shape, cos_half_np, dtype=work_np_dtype
        )
        sin_half_tensor = graph_ops.add_constant(
            network, sin_half_np.shape, sin_half_np, dtype=work_np_dtype
        )

        eps_tensor = graph_ops.add_constant(
            network,
            (1, 1),
            np.array([config.rms_norm_eps], dtype=work_np_dtype),
            dtype=work_np_dtype,
        )
        # -----------------------------------------------------------
        # Embedding lookup
        # -----------------------------------------------------------
        gather = network.add_gather(embedding_table, token_id, 0)
        hidden_state = gather.get_output(0)

        if debug_layer_outputs:
            _mark_debug_output(network, hidden_state, "debug_embed")

        # -----------------------------------------------------------
        # Decoder layers
        # -----------------------------------------------------------
        present_k_outputs = []
        present_v_outputs = []

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            is_dense = layer_idx in mlp_only_set

            result = _add_minicpm5_moe_decoder_layer(
                network=network,
                hidden=hidden_state,
                cache_k=cache_k_inputs[layer_idx],
                cache_v=cache_v_inputs[layer_idx],
                attention_mask=attention_mask,
                position_id=position_id,
                cos_half_tensor=cos_half_tensor,
                sin_half_tensor=sin_half_tensor,
                eps_tensor=eps_tensor,
                weights=weights,
                prefix=prefix,
                hidden_size=hidden,
                attention_size=attention_size,
                kv_attention_size=kv_attention_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                max_cache_length=max_cache_length,
                is_dense=is_dense,
                num_experts=num_experts,
                moe_intermediate=moe_intermediate,
                shared_expert_intermediate=shared_expert_intermediate,
                dense_intermediate=dense_intermediate,
                top_k=top_k,
                routed_scaling_factor=routed_scaling_factor,
                has_shared_expert=has_shared_expert,
                dtype=work_np_dtype,
                quant_ctx=quant_ctx,
                sequence_length=rows,
            )

            hidden_state = result["hidden"]
            present_k_outputs.append(result["present_k"])
            present_v_outputs.append(result["present_v"])

            if debug_layer_outputs:
                _mark_debug_output(network, result["post_attn"], f"debug_post_attn_{layer_idx}")
                _mark_debug_output(network, hidden_state, f"debug_hidden_{layer_idx}")

        # -----------------------------------------------------------
        # Final norm
        # -----------------------------------------------------------
        final_norm = weights.get("final_norm")
        if final_norm is not None and len(final_norm) > 0:
            hidden_state = _apply_norm(
                network,
                hidden_state,
                hidden,
                final_norm,
                None,
                eps_tensor,
                "rmsnorm",
                dtype=work_np_dtype,
            )

        # -----------------------------------------------------------
        # LM head (logits)
        # -----------------------------------------------------------
        if dual_profile:
            # Only the last row's logits are sampled.
            hidden_state = _add_last_row(network, hidden_state, hidden)
        logits = graph_ops.add_matmul_rhs_constant(
            network, hidden_state, hidden, vocab, weights["w_out"], dtype=work_np_dtype
        )
        b_out = np.zeros(vocab, dtype=work_np_dtype)
        logits = graph_ops.add_bias_sum(network, logits, vocab, b_out, dtype=work_np_dtype)

        if work_trt_dtype != trt.float32:
            logits = network.add_cast(logits, trt.float32).get_output(0)

        logits.name = "logits"
        network.mark_output(logits)

        # -----------------------------------------------------------
        # Present K/V outputs
        # -----------------------------------------------------------
        for i in range(num_layers):
            pk = present_k_outputs[i]
            pv = present_v_outputs[i]
            pk.name = graph_ops.layer_tensor_name("present_k", i)
            pv.name = graph_ops.layer_tensor_name("present_v", i)
            network.mark_output(pk)
            network.mark_output(pv)

        # -----------------------------------------------------------
        # Build engine
        # -----------------------------------------------------------
        if verbose:
            print(
                f"[trtmc build] Building MiniCPM5 MoE TRT engine "
                f"({num_layers} layers, hidden={hidden}, "
                f"attn={attention_size}, experts={num_experts}, "
                f"top_k={top_k}, moe_inter={moe_intermediate}, "
                f"shared_expert={has_shared_expert}, "
                f"shared_inter={shared_expert_intermediate}, "
                f"dense_inter={dense_intermediate}, "
                f"dense_layers={sorted(mlp_only_set)}, "
                f"cache={max_cache_length}, precision={precision}, "
                f"prefill_rows={max_prefill if dual_profile else 1}) ...",
                file=sys.stderr,
            )

        plan = builder.build_serialized_network(network, trt_config)
        if plan is None:
            raise RuntimeError("TensorRT engine build failed")

        return bytes(plan)


def _add_swiglu_expert(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    hidden_size: int,
    intermediate_size: int,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    dtype: np.dtype = np.float32,
) -> trt.ITensor:
    """Compute a single SwiGLU expert: down(silu(gate(x)) * up(x))."""
    gate = graph_ops.add_matmul_rhs_constant(
        network, inp, hidden_size, intermediate_size, w_gate, dtype=dtype
    )
    up = graph_ops.add_matmul_rhs_constant(
        network, inp, hidden_size, intermediate_size, w_up, dtype=dtype
    )

    sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID)
    swish = network.add_elementwise(gate, sigmoid.get_output(0), trt.ElementWiseOperation.PROD)
    gated = network.add_elementwise(swish.get_output(0), up, trt.ElementWiseOperation.PROD)

    down = graph_ops.add_matmul_rhs_constant(
        network, gated.get_output(0), intermediate_size, hidden_size, w_down, dtype=dtype
    )
    return down


def _add_packed_swiglu_experts(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    hidden_size: int,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    dtype: np.dtype = np.float32,
) -> trt.ITensor:
    """Compute all expert outputs with three batched matmuls.

    Returns a tensor of shape [num_experts, 1, hidden_size].
    """
    num_experts, _, intermediate_size = w_gate.shape

    inp_3d = network.add_shuffle(inp)
    inp_3d.reshape_dims = (1, 1, hidden_size)

    expert_scale = graph_ops.add_constant(
        network,
        (num_experts, 1, 1),
        np.ones((num_experts, 1, 1), dtype=dtype),
        dtype=dtype,
    )
    batched_inp = network.add_elementwise(
        inp_3d.get_output(0), expert_scale, trt.ElementWiseOperation.PROD
    ).get_output(0)

    gate_w = graph_ops.add_constant(network, w_gate.shape, w_gate, dtype=dtype)
    up_w = graph_ops.add_constant(network, w_up.shape, w_up, dtype=dtype)
    down_w = graph_ops.add_constant(network, w_down.shape, w_down, dtype=dtype)

    gate = network.add_matrix_multiply(
        batched_inp, trt.MatrixOperation.NONE, gate_w, trt.MatrixOperation.NONE
    )
    up = network.add_matrix_multiply(
        batched_inp, trt.MatrixOperation.NONE, up_w, trt.MatrixOperation.NONE
    )

    sigmoid = network.add_activation(gate.get_output(0), trt.ActivationType.SIGMOID)
    swish = network.add_elementwise(
        gate.get_output(0), sigmoid.get_output(0), trt.ElementWiseOperation.PROD
    )
    gated = network.add_elementwise(
        swish.get_output(0), up.get_output(0), trt.ElementWiseOperation.PROD
    )

    down = network.add_matrix_multiply(
        gated.get_output(0), trt.MatrixOperation.NONE, down_w, trt.MatrixOperation.NONE
    )
    return down.get_output(0)


def _add_minicpm5_moe_block(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    num_experts: int,
    moe_intermediate: int,
    shared_expert_intermediate: int,
    top_k: int,
    routed_scaling_factor: float,
    has_shared_expert: bool = True,
    dtype: np.dtype = np.float32,
    quant_ctx=None,
    weight_name: str = "",
    sequence_length: int | None = 1,
) -> trt.ITensor:
    """Add MiniCPM5 MoE block with corrected sigmoid routing and shared experts.

    ``sequence_length`` is the static row count of ``inp`` (``[rows, hidden]``),
    or ``None`` for a runtime-dynamic row count.

    Steps:
      1. FP32 router logits -> sigmoid plus correction bias -> top-k
      2. Gather sigmoid scores, normalize, and apply routed scaling
      3. Compute selected routed experts and add the shared expert output
    """
    # MiniCPM5 keeps the router projection, sigmoid, and choice scores in FP32.
    router_input = network.add_cast(inp, trt.float32).get_output(0)
    router_logits = graph_ops.add_matmul_rhs_constant(
        network,
        router_input,
        hidden_size,
        num_experts,
        weights[f"{prefix}.router"],
        dtype=np.float32,
    )
    scores = network.add_activation(router_logits, trt.ActivationType.SIGMOID).get_output(0)
    correction = weights.get(f"{prefix}.router_score_correction")
    if correction is None:
        correction = np.zeros(num_experts, dtype=np.float32)
    correction_tensor = graph_ops.add_constant(
        network, (1, num_experts), correction.reshape(1, num_experts), dtype=np.float32
    )
    choice_scores = network.add_elementwise(
        scores, correction_tensor, trt.ElementWiseOperation.SUM
    ).get_output(0)

    # The supported checkpoint uses one routing group, so group selection is a no-op.
    topk = network.add_topk(choice_scores, trt.TopKOperation.MAX, top_k, 1 << 1)
    top_indices = topk.get_output(1)  # [1, top_k]

    selected_scores = _gather_topk_scores(network, scores, top_indices)
    score_sum = network.add_reduce(
        selected_scores, trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
    ).get_output(0)
    epsilon = graph_ops.add_constant(
        network, (1, 1), np.array([[1e-20]], dtype=np.float32), dtype=np.float32
    )
    denominator = network.add_elementwise(
        score_sum, epsilon, trt.ElementWiseOperation.SUM
    ).get_output(0)
    normalized = network.add_elementwise(
        selected_scores, denominator, trt.ElementWiseOperation.DIV
    ).get_output(0)
    scaling = graph_ops.add_constant(
        network, (1, 1), np.array([[routed_scaling_factor]], dtype=np.float32), dtype=np.float32
    )
    scaled = network.add_elementwise(normalized, scaling, trt.ElementWiseOperation.PROD).get_output(
        0
    )
    routed_weights = network.add_cast(scaled, inp.dtype).get_output(0)

    if sequence_length != 1:
        if quant_ctx is not None:
            raise NotImplementedError("multi-row MiniCPM5-MoE blocks do not support quantization")
        routed_result = _add_routed_experts_rows(
            network,
            inp,
            top_indices,
            routed_weights,
            weights,
            prefix,
            hidden_size,
            num_experts,
            dtype=dtype,
        )
        return _add_shared_expert(
            network,
            inp,
            routed_result,
            weights,
            prefix,
            hidden_size,
            shared_expert_intermediate,
            has_shared_expert=has_shared_expert,
            dtype=dtype,
        )

    if quant_ctx is not None and quant_ctx.should_quantize(f"{weight_name}.experts.w_gate"):
        # Gathered FP4 experts: only the selected experts are read and evaluated.
        return quant_ctx.gathered_moe(
            network, inp, top_indices, routed_weights, weight_name, hidden_size
        )

    # 5. Compute all expert outputs with three packed batched matmuls.
    expert_outputs = _add_packed_swiglu_experts(
        network,
        inp,
        hidden_size,
        weights[f"{prefix}.experts.w_gate"],
        weights[f"{prefix}.experts.w_up"],
        weights[f"{prefix}.experts.w_down"],
        dtype=dtype,
    )

    # 6. Gather selected experts, scale, and sum
    routed_result = None
    for k in range(top_k):
        idx_slice = network.add_slice(top_indices, start=(0, k), shape=(1, 1), stride=(1, 1))
        idx_flat = network.add_shuffle(idx_slice.get_output(0))
        idx_flat.reshape_dims = (1,)

        w_slice = network.add_slice(routed_weights, start=(0, k), shape=(1, 1), stride=(1, 1))
        w_reshape = network.add_shuffle(w_slice.get_output(0))
        w_reshape.reshape_dims = (1, 1, 1)

        expert_out = network.add_gather(expert_outputs, idx_flat.get_output(0), 0)

        scaled_expert = network.add_elementwise(
            expert_out.get_output(0), w_reshape.get_output(0), trt.ElementWiseOperation.PROD
        )
        scaled_flat = network.add_shuffle(scaled_expert.get_output(0))
        scaled_flat.reshape_dims = (1, hidden_size)

        if routed_result is None:
            routed_result = scaled_flat.get_output(0)
        else:
            sum_layer = network.add_elementwise(
                routed_result, scaled_flat.get_output(0), trt.ElementWiseOperation.SUM
            )
            routed_result = sum_layer.get_output(0)

    return _add_shared_expert(
        network,
        inp,
        routed_result,
        weights,
        prefix,
        hidden_size,
        shared_expert_intermediate,
        has_shared_expert=has_shared_expert,
        dtype=dtype,
    )


def _gather_topk_scores(
    network: trt.INetworkDefinition,
    scores: trt.ITensor,
    top_indices: trt.ITensor,
) -> trt.ITensor:
    gather = network.add_gather(scores, top_indices, 1)
    gather.num_elementwise_dims = 1
    return gather.get_output(0)


def _add_shared_expert(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    routed_result: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    shared_expert_intermediate: int,
    *,
    has_shared_expert: bool,
    dtype: np.dtype,
) -> trt.ITensor:
    """Add the always-active shared expert to the routed output."""
    if not has_shared_expert:
        # Pure routed MoE (MiniCPM5-MoE): no shared expert
        return routed_result

    # The shared expert is added without a learned output gate.
    shared_out = _add_swiglu_expert(
        network,
        inp,
        hidden_size,
        shared_expert_intermediate,
        weights[f"{prefix}.shared_expert.w_gate"],
        weights[f"{prefix}.shared_expert.w_up"],
        weights[f"{prefix}.shared_expert.w_down"],
        dtype=dtype,
    )

    # 8. Gate shared expert with sigmoid
    shared_gate_w = weights.get(f"{prefix}.shared_expert_gate")
    if shared_gate_w is not None:
        # shared_expert_gate weight shape: [1, hidden] — compute gate score
        # gate = sigmoid(inp @ shared_expert_gate^T) where inp is [1, hidden]
        # shared_gate_w stored as raw [1, hidden], use as matmul constant
        gate_score = graph_ops.add_matmul_rhs_constant(
            network, inp, hidden_size, 1, shared_gate_w.reshape(-1, 1), dtype=dtype
        )
        gate_sigmoid = network.add_activation(gate_score, trt.ActivationType.SIGMOID)
        shared_gated = network.add_elementwise(
            shared_out, gate_sigmoid.get_output(0), trt.ElementWiseOperation.PROD
        )
        shared_final = shared_gated.get_output(0)
    else:
        shared_final = shared_out

    # 9. Combine: routed_output + gated_shared_output
    combined = network.add_elementwise(routed_result, shared_final, trt.ElementWiseOperation.SUM)

    return combined.get_output(0)


def _add_routed_experts_rows(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    top_indices: trt.ITensor,
    top_weights: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    num_experts: int,
    *,
    dtype: np.dtype,
) -> trt.ITensor:
    """Routed experts for ``[rows, hidden]`` input.

    Every expert runs on every row with three batched matmuls, so the expert
    weights are read once per launch whatever the row count. Each row then
    sums the expert outputs weighted by its renormalized top-k weights;
    unselected experts get weight zero.
    """
    # Dense routing weights [rows, experts]: one-hot(top_indices) * top_weights.
    expert_ids = graph_ops.add_constant(
        network,
        (1, 1, num_experts),
        np.arange(num_experts, dtype=np.int32).reshape(1, 1, num_experts),
        dtype=np.int32,
    )
    idx_3d = network.add_shuffle(top_indices)
    idx_3d.reshape_dims = (0, 0, 1)
    selected = network.add_elementwise(
        idx_3d.get_output(0), expert_ids, trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    one_hot = network.add_cast(selected, top_weights.dtype).get_output(0)
    w_3d = network.add_shuffle(top_weights)
    w_3d.reshape_dims = (0, 0, 1)
    weighted = network.add_elementwise(
        one_hot, w_3d.get_output(0), trt.ElementWiseOperation.PROD
    ).get_output(0)
    dense_weights = network.add_reduce(
        weighted, trt.ReduceOperation.SUM, 1 << 1, keep_dims=False
    ).get_output(0)  # [rows, experts]

    # All expert outputs [experts, rows, hidden].
    expert_outputs = _add_packed_swiglu_experts_rows(
        network,
        inp,
        hidden_size,
        weights[f"{prefix}.experts.w_gate"],
        weights[f"{prefix}.experts.w_up"],
        weights[f"{prefix}.experts.w_down"],
        dtype=dtype,
    )

    # [rows, experts] -> [experts, rows, 1], scale, and sum over experts.
    w_t = network.add_shuffle(dense_weights)
    w_t.first_transpose = (1, 0)
    w_t.reshape_dims = (0, 0, 1)
    scaled = network.add_elementwise(
        expert_outputs, w_t.get_output(0), trt.ElementWiseOperation.PROD
    ).get_output(0)
    return network.add_reduce(scaled, trt.ReduceOperation.SUM, 1 << 0, keep_dims=False).get_output(
        0
    )


def _add_packed_swiglu_experts_rows(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    hidden_size: int,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    *,
    dtype: np.dtype = np.float32,
) -> trt.ITensor:
    """Evaluate every expert on ``[rows, hidden]``; returns ``[experts, rows, hidden]``."""
    num_experts = w_gate.shape[0]
    inp_3d = network.add_shuffle(inp)
    inp_3d.reshape_dims = (1, -1, hidden_size)
    expert_scale = graph_ops.add_constant(
        network,
        (num_experts, 1, 1),
        np.ones((num_experts, 1, 1), dtype=dtype),
        dtype=dtype,
    )
    batched_inp = network.add_elementwise(
        inp_3d.get_output(0), expert_scale, trt.ElementWiseOperation.PROD
    ).get_output(0)

    gate_w = graph_ops.add_constant(network, w_gate.shape, w_gate, dtype=dtype)
    up_w = graph_ops.add_constant(network, w_up.shape, w_up, dtype=dtype)
    down_w = graph_ops.add_constant(network, w_down.shape, w_down, dtype=dtype)
    gate = network.add_matrix_multiply(
        batched_inp, trt.MatrixOperation.NONE, gate_w, trt.MatrixOperation.NONE
    ).get_output(0)
    up = network.add_matrix_multiply(
        batched_inp, trt.MatrixOperation.NONE, up_w, trt.MatrixOperation.NONE
    ).get_output(0)
    sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID)
    swish = network.add_elementwise(
        gate, sigmoid.get_output(0), trt.ElementWiseOperation.PROD
    ).get_output(0)
    gated = network.add_elementwise(swish, up, trt.ElementWiseOperation.PROD).get_output(0)
    return network.add_matrix_multiply(
        gated, trt.MatrixOperation.NONE, down_w, trt.MatrixOperation.NONE
    ).get_output(0)


def _add_last_row(network: trt.INetworkDefinition, rows: trt.ITensor, width: int) -> trt.ITensor:
    """Slice ``[rows, width]`` to its last row, ``[1, width]``."""
    shape = network.add_shape(rows).get_output(0)
    one_row = graph_ops.add_constant(
        network, (2,), np.array([1, width], dtype=np.int64), dtype=np.int64
    )
    start = network.add_elementwise(shape, one_row, trt.ElementWiseOperation.SUB).get_output(0)
    slicer = network.add_slice(rows, start=(0, 0), shape=(0, 0), stride=(1, 1))
    slicer.set_input(1, start)
    slicer.set_input(2, one_row)
    return slicer.get_output(0)


def _add_minicpm5_moe_decoder_layer(
    *,
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    cache_k: trt.ITensor,
    cache_v: trt.ITensor,
    attention_mask: trt.ITensor,
    position_id: trt.ITensor,
    cos_half_tensor: trt.ITensor,
    sin_half_tensor: trt.ITensor,
    eps_tensor: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    attention_size: int,
    kv_attention_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_cache_length: int,
    is_dense: bool,
    num_experts: int,
    moe_intermediate: int,
    shared_expert_intermediate: int,
    dense_intermediate: int,
    top_k: int,
    routed_scaling_factor: float,
    has_shared_expert: bool = True,
    dtype: np.dtype = np.float32,
    quant_ctx=None,
    sequence_length: int | None = 1,
) -> dict[str, trt.ITensor]:
    """Add one MiniCPM5 MoE decoder layer: attention + (dense MLP or MoE)."""

    # Attention block (pre-norm -> QKV -> RoPE -> cache -> attn -> out proj)
    attn = graph_blocks.add_attention_block(
        network,
        hidden,
        cache_k,
        cache_v,
        attention_mask,
        position_id,
        weights=weights,
        prefix=prefix,
        hidden_size=hidden_size,
        attention_size=attention_size,
        kv_attention_size=kv_attention_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_cache_length=max_cache_length,
        eps_tensor=eps_tensor,
        norm_type="rmsnorm",
        position_type="rope",
        dtype=dtype,
        cos_half_tensor=cos_half_tensor,
        sin_half_tensor=sin_half_tensor,
        rotary_embedding_dim=head_dim,
        quant_ctx=quant_ctx,
        sequence_length=sequence_length,
    )
    attn_out = attn["attn_out"]

    # Residual connection
    residual1 = network.add_elementwise(hidden, attn_out, trt.ElementWiseOperation.SUM)

    # Post-attention RMSNorm
    norm2 = _apply_norm(
        network,
        residual1.get_output(0),
        hidden_size,
        weights[f"{prefix}.post_attn_norm"],
        None,
        eps_tensor,
        "rmsnorm",
        dtype=dtype,
    )

    # MLP: either dense SwiGLU or MoE (with optional shared expert)
    if is_dense:
        mlp_out = graph_blocks.add_swiglu_mlp(
            network,
            norm2,
            weights=weights,
            prefix=prefix,
            hidden_size=hidden_size,
            mlp_size=dense_intermediate,
            dtype=dtype,
        )
    else:
        mlp_out = _add_minicpm5_moe_block(
            network,
            norm2,
            weights,
            prefix,
            hidden_size,
            num_experts,
            moe_intermediate,
            shared_expert_intermediate,
            top_k,
            routed_scaling_factor,
            has_shared_expert=has_shared_expert,
            dtype=dtype,
            quant_ctx=quant_ctx,
            weight_name=prefix,
            sequence_length=sequence_length,
        )

    # Residual connection
    residual2 = network.add_elementwise(
        residual1.get_output(0), mlp_out, trt.ElementWiseOperation.SUM
    )

    return {
        "hidden": residual2.get_output(0),
        "post_attn": residual1.get_output(0),
        "present_k": attn["present_k"],
        "present_v": attn["present_v"],
    }


_BUNDLE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.model",
)


def _add_checkpoint_notices(writer: "BundleWriter", model_dir: Path) -> None:
    writer.add_bytes("notices/minicpm5_moe.txt", Path(__file__).with_name("NOTICE").read_bytes())
    for notice_name in ("LICENSE", "NOTICE", "README.md"):
        candidate = model_dir / notice_name
        if candidate.is_file():
            writer.add_bytes(f"notices/checkpoint/{notice_name}", candidate.read_bytes())


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _runtime_config(
    model_dir: Path, config: ModelConfig, model: _MiniCPM5MoeModel, **updates
) -> dict:
    runtime = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": config.num_key_value_heads,
        "head_dim": config.head_dim,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }
    generation_path = model_dir / "generation_config.json"
    if generation_path.is_file():
        generation = json.loads(generation_path.read_text(encoding="utf-8"))
        if not isinstance(generation, dict):
            raise ValueError("generation_config.json must contain one JSON object")
        if "eos_token_id" in generation:
            runtime["eos_token_id"] = generation["eos_token_id"]
    runtime.update(updates)
    return runtime


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one MiniCPM5-MoE bundle."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("minicpm5_moe does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("minicpm5_moe does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("minicpm5_moe does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("minicpm5_moe does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("minicpm5_moe does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task != "text_generation":
        raise ValueError("minicpm5_moe supports only task=text_generation")

    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if str(config.model_type).lower() != "minicpm5_moe":
        raise ValueError(f"MiniCPM5-MoE does not support model_type={config.model_type!r}")
    if not config.raw.get("use_gated_attention", False):
        raise NotImplementedError("MiniCPM5-MoE requires use_gated_attention=true")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16"}:
        raise NotImplementedError("MiniCPM5-MoE currently supports fp16 and fp32 engine precision")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 256),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("MiniCPM5-MoE max_sequence_length exceeds checkpoint context capacity")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError(
            f"MiniCPM5-MoE does not support quantization={request.quantization!r}"
        )
    if request.fp32_layers:
        raise NotImplementedError("MiniCPM5-MoE does not expose mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("MiniCPM5-MoE does not support MTP speculative decoding")
    parallel = ParallelConfig(
        tp_size=_positive_int(request.tensor_parallel_size, "tensor_parallel_size")
    )
    parallel.validate()
    if parallel.enabled:
        raise NotImplementedError("MiniCPM5-MoE currently supports tensor_parallel_size=1")
    model = _MiniCPM5MoeModel()
    config.raw["_model_dir"] = str(model_dir)
    quant_ctx = None
    weights = model.load_weights(str(model_dir), config, precision=precision, quant_ctx=quant_ctx)
    writer.set_header(family="minicpm5_moe", task=request.task, backend=request.backend)
    _add_checkpoint_notices(writer, model_dir)
    if parallel.enabled:
        for rank in range(parallel.tp_size):
            plan = model.build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                quant_ctx=None,
                verbose=bool(request.verbose),
                debug_layer_outputs=False,
                parallel_config=parallel.for_rank(rank),
            )
            writer.add_bytes(f"engine.rank{rank}.plan", plan)
        layout = "dual_profile"
    else:
        dual_profile = True
        plan = model.build_engine(
            config,
            weights,
            max_sequence_length,
            precision=precision,
            quant_ctx=quant_ctx,
            verbose=bool(request.verbose),
            debug_layer_outputs=False,
            parallel_config=parallel,
            dual_profile=dual_profile,
        )
        writer.add_bytes("engine.plan", plan)
        layout = "dual_profile" if dual_profile else "single"
    writer.add_json(
        "runtime.json",
        _runtime_config(
            model_dir,
            config,
            model,
            precision=precision,
            max_cache_length=max_sequence_length,
            decoder_engine_layout=layout,
            tensor_parallel_size=parallel.tp_size,
            tensor_parallel_mode="tensor_parallel" if parallel.enabled else "single",
        ),
    )
    for filename in _BUNDLE_FILES:
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
