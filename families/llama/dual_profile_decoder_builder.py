# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dual-profile decoder engine builder — single engine, two optimization profiles.

Produces one TensorRT engine that handles both prefill (multi-token) and
decode (single-token) phases by switching between two optimization profiles
at runtime:
  * Profile 0 (prefill): Sq ranges over [1, opt=opt_prefill_length, max=max_prefill_length].
    TensorRT picks batched MHA kernels (e.g. ``_gemm_mha_v2``) at opt Sq.
  * Profile 1 (decode): Sq fixed to 1. TensorRT picks the GEMV fast-path
    (``_gemv_mha_v1``).

Both profiles use the same graph and weights — only the optimization
profile differs, so the engine's weights live once in GPU memory and the
C++ runtime creates two ``IExecutionContext``s (one per profile) that
share the engine.

Scope: covers the same architectural variants the explicit
``standard_decoder_builder`` supports — RMSNorm or LayerNorm; SwiGLU or
GeluFC MLP; RoPE (full / partial / interleaved), learned absolute, or
ALiBi position; sequential or parallel residual; optional q/k_norm,
QKV/output/MLP biases, and a Bloom-style embedding LayerNorm. Prepared
ModelOpt FP8/NVFP4 projections retain source packed weights and calibrated
scales through family-owned ``PreparedLinear`` TensorRT Q/DQ graphs. Per-layer
debug outputs, hidden-state outputs, and the VL ``embed_input`` path stay
on ``standard_decoder_builder`` for now and are dispatched there from
inside ``build_standard_decoder_engine``.

Tensor contract for the TensorRT native KV-cache path:
  Inputs (Sq varies by profile; cache capacity is static)
    token_id        int32   (-1,)
    position_id     int32   (-1,)
    cache_write_indices int32 (1,)                   # update start offset
    key_value_lengths   int32 (1,)                   # active length after update
    cache_k_i       bf16 (1, Hkv, capacity, D)       # user-owned static buffer
    cache_v_i       bf16 (1, Hkv, capacity, D)       # user-owned static buffer
  Outputs
    logits          float32 (1, vocab)               # last-row sliced inside the engine
    present_k_i     bf16 (1, Hkv, capacity, D)       # aliases cache_k_i
    present_v_i     bf16 (1, Hkv, capacity, D)       # aliases cache_v_i

The dense-mask path covers Llama checkpoints outside the native-KV contract.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import numpy as np
import tensorrt as trt
from .build_routing import dense_attention_mask_profile_error
from .native_kv_attention_builder import (
    EXPLICIT_ATTENTION_PREFILL_CHUNK_TOKENS,
    add_active_prefix_causal_masks,
)

from . import graph_ops
from . import graph_blocks

if TYPE_CHECKING:
    from .config import ModelConfig
    from .checkpoint_mapper import WeightDict

# Tactic-selection point for the native-KV active key-row count (typical chat
# and benchmark contexts); any count from 1 to the cache capacity is valid.
NATIVE_KV_ACTIVE_KEY_ROWS_OPTIMUM = 256


def _const_in_work_dtype(
    network: trt.INetworkDefinition,
    shape: tuple,
    values: np.ndarray,
    work_np_dtype: np.dtype,
    work_trt_dtype: trt.DataType,
) -> trt.ITensor:
    """Create a constant in work_np_dtype storage and cast it to work_trt_dtype.

    Needed for bf16 builds: the dual-profile builder stores bf16 weights
    on disk as fp16 (work_np_dtype = np.float16), but the runtime tensor
    must be bfloat16 to match the rest of the graph. ``add_constant``
    alone produces an fp16 constant — we need an explicit cast to
    bfloat16 so layers like IRotaryEmbeddingLayer (which require all
    inputs to share a dtype) accept it. fp16 / fp32 builds are no-ops
    because work_np_dtype maps directly to work_trt_dtype.
    """
    const = graph_ops.add_constant(network, shape, values, dtype=work_np_dtype)
    if const.dtype != work_trt_dtype:
        const = network.add_cast(const, work_trt_dtype).get_output(0)
    return const


def _make_matmul_fn(
    network: trt.INetworkDefinition,
    dtype: np.dtype,
    quant_ctx=None,
):
    """Create the Llama projection matmul callable."""

    def matmul(lhs, lhs_w, rhs_w, rhs_weights, weight_name):
        if quant_ctx is not None:
            return quant_ctx.maybe_quantized_matmul(
                network, lhs, lhs_w, rhs_w, rhs_weights, weight_name, dtype=dtype
            )
        return graph_ops.add_matmul_rhs_constant(
            network, lhs, lhs_w, rhs_w, rhs_weights, dtype=dtype
        )

    return matmul


def _norm_multi(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    hidden: int,
    gamma: np.ndarray,
    beta: np.ndarray | None,
    eps_tensor: trt.ITensor,
    norm_type: str,
    dtype: np.dtype,
) -> trt.ITensor:
    if norm_type == "layernorm":
        if beta is None:
            beta = np.zeros(hidden, dtype=np.float32)
        return graph_ops.add_layer_norm(network, inp, hidden, gamma, beta, eps_tensor, dtype=dtype)
    return graph_ops.add_rms_norm(network, inp, hidden, gamma, eps_tensor, dtype=dtype)


# ---------------------------------------------------------------------------
# MLP helpers.
# ---------------------------------------------------------------------------


def _swiglu_mlp(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    *,
    matmul,
    weights: "WeightDict",
    prefix: str,
    hidden: int,
    mlp_size: int,
) -> trt.ITensor:
    gate = matmul(inp, hidden, mlp_size, weights[f"{prefix}.w_gate"], f"{prefix}.w_gate")
    up = matmul(inp, hidden, mlp_size, weights[f"{prefix}.w_up"], f"{prefix}.w_up")
    sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID)
    swish = network.add_elementwise(gate, sigmoid.get_output(0), trt.ElementWiseOperation.PROD)
    gated = network.add_elementwise(swish.get_output(0), up, trt.ElementWiseOperation.PROD)
    mlp_out = matmul(
        gated.get_output(0), mlp_size, hidden, weights[f"{prefix}.w_down"], f"{prefix}.w_down"
    )
    return mlp_out


def _gelu_fc_mlp(
    network: trt.INetworkDefinition,
    inp: trt.ITensor,
    *,
    matmul,
    weights: "WeightDict",
    prefix: str,
    hidden: int,
    mlp_size: int,
    activation: str,
    work_np_dtype: np.dtype,
) -> trt.ITensor:
    fc1 = matmul(inp, hidden, mlp_size, weights[f"{prefix}.w_fc1"], f"{prefix}.w_fc1")
    fc1_bias = weights.get(f"{prefix}.fc1_bias")
    if fc1_bias is not None:
        fc1 = graph_ops.add_bias_sum(network, fc1, mlp_size, fc1_bias, dtype=work_np_dtype)
    activated = graph_ops.add_activation(network, fc1, activation, dtype=work_np_dtype)
    fc2 = matmul(activated, mlp_size, hidden, weights[f"{prefix}.w_fc2"], f"{prefix}.w_fc2")
    fc2_bias = weights.get(f"{prefix}.fc2_bias")
    if fc2_bias is not None:
        fc2 = graph_ops.add_bias_sum(network, fc2, hidden, fc2_bias, dtype=work_np_dtype)
    return fc2


# ---------------------------------------------------------------------------
# Config guard.
# ---------------------------------------------------------------------------


def _supports_config(config: "ModelConfig", weights: "WeightDict") -> None:
    """Reject configs the dual-profile builder cannot handle."""
    model_type = getattr(config, "model_type", "").lower()
    if "moe" in model_type or "mamba" in model_type or "rwkv" in model_type:
        raise NotImplementedError(
            f"dual_profile_decoder_builder does not support model_type={model_type!r}"
        )
    if "embedding" not in weights:
        raise NotImplementedError("missing embedding weight")
    if "final_norm" not in weights:
        raise NotImplementedError("missing final_norm weight")


# ---------------------------------------------------------------------------
# Main builder.
# ---------------------------------------------------------------------------


def build_dual_profile_decoder_engine(
    config: "ModelConfig",
    weights: "WeightDict",
    max_cache_length: int,
    *,
    precision: str = "fp16",
    opt_prefill_length: int = 64,
    max_prefill_length: int | None = None,
    norm_type: str = "rmsnorm",
    mlp_type: str = "swiglu",
    position_type: str = "rope",
    activation: str = "silu",
    partial_rotary_factor: float = 1.0,
    interleaved_rope: bool = False,
    parallel_residual: bool = False,
    scale_attn_weights: bool = True,
    alibi_bias_scale: float = 1.0,
    verbose: bool = False,
    profile_mode: str = "dual_profile",
    native_kv_cache: bool = False,
    runtime_sized_kv_cache: bool = False,
    quant_ctx=None,
    single_forward: bool = False,
) -> bytes:
    """Build a prefill/decode-capable dynamic-Sq decoder engine.

    ``norm_type`` / ``mlp_type`` / ``position_type`` / ``activation`` /
    ``partial_rotary_factor`` / ``interleaved_rope`` / ``parallel_residual`` /
    ``scale_attn_weights`` mirror the same parameters on
    ``build_standard_decoder_engine``.
    ``alibi_bias_scale`` is multiplied into ALiBi slopes before they are added
    through the native attention mask.

    ``profile_mode`` controls which optimization profiles are emitted:

    * ``"dual_profile"``: one prefill profile followed by one decode profile.
    * ``"prefill"``: one prefill profile only. This is used by split-engine
      bundles, where decode is served by a separate fixed-Sq=1 engine.
    * ``"decode"``: one fixed-Sq=1 profile only. This is the decode half of a
      split-engine bundle.


    ``native_kv_cache`` selects TensorRT's ``IKVCacheUpdateLayer`` and a
    primitive attention graph with an explicit active-prefix causal mask.
    Llama enables it internally by default; it is not exposed as a user build
    flag.

    ``runtime_sized_kv_cache`` makes the standard cache row dimension dynamic
    from one row through the bundle capacity.
    """
    _supports_config(config, weights)
    if single_forward and position_type == "alibi":
        raise ValueError("single forward pass does not support ALiBi")
    if single_forward and (
        native_kv_cache or runtime_sized_kv_cache or quant_ctx is not None
        or profile_mode != "prefill"
    ):
        raise ValueError("full forward requires an unquantized, cache-free prefill profile")
    if quant_ctx is not None and native_kv_cache:
        raise NotImplementedError("native Llama KV cache does not support quantized builds")
    if profile_mode not in ("dual_profile", "prefill", "decode"):
        raise ValueError(
            f"profile_mode must be 'dual_profile', 'prefill', or 'decode', got {profile_mode!r}"
        )

    if max_prefill_length is None:
        max_prefill_length = max_cache_length
    if native_kv_cache or runtime_sized_kv_cache:
        # Physical KV capacity and one TensorRT enqueue's query length are
        # separate limits. Keep the complete model context in the cache while
        # bounding the explicit score matrix; the runtime transparently
        # advances through multiple chunks. Clamp explicit caller overrides as
        # well as the default so they cannot bypass this safety bound.
        max_prefill_length = min(max_prefill_length, EXPLICIT_ATTENTION_PREFILL_CHUNK_TOKENS)
    max_prefill_length = max(1, min(max_prefill_length, max_cache_length))
    opt_prefill_length = max(1, min(opt_prefill_length, max_prefill_length))
    # A decode-only build emits just the fixed one-row profile, so only a
    # prefill profile can carry the oversized mask.
    if not native_kv_cache and profile_mode != "decode":
        mask_error = dense_attention_mask_profile_error(max_prefill_length, max_cache_length)
        if mask_error is not None:
            raise ValueError(mask_error)

    if native_kv_cache and position_type == "alibi":
        raise NotImplementedError("TensorRT native KV cache prototype does not support ALiBi")
    if native_kv_cache and runtime_sized_kv_cache:
        raise ValueError("native Llama KV cache has one fixed physical capacity")

    attention_size = weights.get("_attention_size", config.attention_size)
    mlp_size = weights.get("_mlp_size", config.intermediate_size)
    hidden = config.hidden_size
    vocab = config.vocab_size
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = attention_size // num_heads
    kv_attention_size = graph_blocks.infer_kv_attention_size(
        weights, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    rotary_embedding_dim = int(head_dim * partial_rotary_factor)
    native_rope_inv_freq: np.ndarray | None = None
    if native_kv_cache and position_type == "rope":
        rope_scaling = config.raw.get("rope_parameters") or config.raw.get("rope_scaling")
        native_rope_inv_freq = graph_ops.make_native_active_rope_inv_freq(
            head_dim,
            config.rope_theta,
            partial_rotary_factor,
            rope_scaling=rope_scaling,
        )

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    trt_config = builder.create_builder_config()
    trt_config.builder_optimization_level = (
        1 if quant_ctx is None else quant_ctx.builder_optimization_level
    )
    if single_forward and precision == "fp32":
        # The full-forward FP32 oracle uses strict FP32 matmuls. TF32's
        # truncated mantissa accumulates visible logit error over the stack.
        trt_config.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None and quant_ctx.disable_dual_gemm_fusion:
        trt_config.build_route = "-peep:match_dual_gemm=off"
    if quant_ctx is not None:
        # Keep per-layer tactic details so the plan inspector shows the quantized GEMM kernels.
        trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # Native full-context Llama builds can require substantial tactic workspace
    # while TensorRT compiles the primitive attention graph. This is build-time
    # scratch only (it is not serialized as runtime KV memory), and the limit
    # does not allocate the bytes eagerly. Other paths keep TensorRT's device
    # default instead of imposing the former 1 GiB cap.
    if native_kv_cache:
        trt_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)

    if precision == "fp16":
        work_np_dtype, work_trt_dtype = np.float16, trt.float16
    elif precision == "bf16":
        work_np_dtype, work_trt_dtype = np.float16, trt.bfloat16
    else:
        work_np_dtype, work_trt_dtype = np.float32, trt.float32

    # ---- Inputs (dynamic Sq) ---------------------------------------------
    token_id = network.add_input("token_id", trt.int32, (-1,))
    position_id = network.add_input("position_id", trt.int32, (-1,))
    attention_mask: trt.ITensor | None = None
    cache_write_indices: trt.ITensor | None = None
    key_value_lengths: trt.ITensor | None = None
    key_positions: trt.ITensor | None = None
    if native_kv_cache:
        cache_write_indices = network.add_input("cache_write_indices", trt.int32, (1,))
        key_value_lengths = network.add_input("key_value_lengths", trt.int32, (1,))
        # 0..R-1 for the cache rows attention reads; R is bucketed by the runtime.
        key_positions = network.add_input("key_positions", trt.int32, (-1,))
    else:
        attention_mask = network.add_input("attention_mask", trt.float32, (-1, -1))

    cache_shape: tuple[int, ...]
    if native_kv_cache:
        cache_shape = (1, num_kv_heads, max_cache_length, head_dim)
    elif runtime_sized_kv_cache:
        cache_shape = (-1, kv_attention_size)
    else:
        cache_shape = (max_cache_length, kv_attention_size)
    packed_cache = bool(weights.get("_fp8_kv_cache", False))
    if packed_cache and (native_kv_cache or single_forward):
        raise ValueError("Packed Llama KV requires the prepared dual-profile cache layout")
    cache_dtype = trt.DataType.FP8 if packed_cache else work_trt_dtype
    cache_k_inputs: list[trt.ITensor] = []
    cache_v_inputs: list[trt.ITensor] = []
    for i in range(0 if single_forward else num_layers):
        ck = network.add_input(
            graph_ops.layer_tensor_name("cache_k", i), cache_dtype, cache_shape
        )
        cv = network.add_input(
            graph_ops.layer_tensor_name("cache_v", i), cache_dtype, cache_shape
        )
        cache_k_inputs.append(ck)
        cache_v_inputs.append(cv)

    # Cast the dense mask to compute dtype for elementwise broadcast.
    attention_mask_work: trt.ITensor | None = attention_mask
    if attention_mask is not None and work_trt_dtype != trt.float32:
        attention_mask_work = network.add_cast(attention_mask, work_trt_dtype).get_output(0)

    # Prefill/decode optimization profiles — same graph, different Sq / cache.
    def _add_profile(opt_sq: int, max_sq: int, *, fixed: bool = False):
        prof = builder.create_optimization_profile()
        min_sq = opt_sq if fixed else 1
        opt_cache_rows = max_cache_length
        prof.set_shape("token_id", (min_sq,), (opt_sq,), (max_sq,))
        prof.set_shape("position_id", (min_sq,), (opt_sq,), (max_sq,))
        if native_kv_cache:
            prof.set_shape(
                "key_positions",
                (1,),
                (min(NATIVE_KV_ACTIVE_KEY_ROWS_OPTIMUM, max_cache_length),),
                (max_cache_length,),
            )
        if single_forward:
            prof.set_shape("attention_mask", (min_sq, min_sq), (opt_sq, opt_sq), (max_sq, max_sq))
        elif not native_kv_cache:
            prof.set_shape(
                "attention_mask",
                (min_sq, (1 if runtime_sized_kv_cache else max_cache_length) + min_sq),
                (
                    opt_sq,
                    (opt_cache_rows if runtime_sized_kv_cache else max_cache_length) + opt_sq,
                ),
                (max_sq, max_cache_length + max_sq),
            )
        if runtime_sized_kv_cache:
            for i in range(num_layers):
                for prefix in ("cache_k", "cache_v"):
                    prof.set_shape(
                        graph_ops.layer_tensor_name(prefix, i),
                        (1, kv_attention_size),
                        (opt_cache_rows, kv_attention_size),
                        (max_cache_length, kv_attention_size),
                    )
        trt_config.add_optimization_profile(prof)

    if profile_mode == "prefill":
        _add_profile(opt_prefill_length, max_prefill_length, fixed=False)
    elif profile_mode == "decode":
        _add_profile(1, 1, fixed=True)
    else:
        _add_profile(opt_prefill_length, max_prefill_length, fixed=False)
        _add_profile(1, 1, fixed=True)

    # ---- Shared constants ------------------------------------------------
    embedding_table = _const_in_work_dtype(
        network, (vocab, hidden), weights["embedding"], work_np_dtype, work_trt_dtype
    )

    # Native KV derives RoPE only for runtime-active positions, so the engine
    # stores a small [D/2] inverse-frequency constant instead of serializing an
    # O(context_capacity) table. The dense-mask graph uses its indexed table.
    cos_half_table: trt.ITensor | None = None
    sin_half_table: trt.ITensor | None = None
    rope_position_id: trt.ITensor | None = position_id
    if position_type == "rope":
        graph_ops.validate_native_rope_dim(rotary_embedding_dim)
        if native_kv_cache:
            assert native_rope_inv_freq is not None
            cos_half_table, sin_half_table = graph_ops.add_active_rope_cache(
                network,
                position_id,
                native_rope_inv_freq,
                work_trt_dtype,
            )
            rope_position_id = None
        else:
            kmax = max_cache_length + max_prefill_length
            cos_half_np = graph_ops.make_rope_table_half_dim(
                kmax,
                head_dim,
                config.rope_theta,
                True,
                partial_rotary_factor,
                interleaved=interleaved_rope,
                rope_scaling=config.raw.get("rope_scaling"),
            )
            sin_half_np = graph_ops.make_rope_table_half_dim(
                kmax,
                head_dim,
                config.rope_theta,
                False,
                partial_rotary_factor,
                interleaved=interleaved_rope,
                rope_scaling=config.raw.get("rope_scaling"),
            )
            # BF16 must round directly from the FP32 indexed table. Routing
            # through FP16 storage would introduce FP16 -> BF16 double rounding.
            rope_np_dtype = np.float32 if work_trt_dtype == trt.bfloat16 else work_np_dtype
            cos_half_table = _const_in_work_dtype(
                network, cos_half_np.shape, cos_half_np, rope_np_dtype, work_trt_dtype
            )
            sin_half_table = _const_in_work_dtype(
                network, sin_half_np.shape, sin_half_np, rope_np_dtype, work_trt_dtype
            )

    # Learned position embedding (GPT-2 / OPT / GPT-Neo / XGLM).
    position_embed_table: trt.ITensor | None = None
    if position_type == "learned":
        pos_embed_np = weights["position_embedding"]
        position_embed_table = _const_in_work_dtype(
            network, pos_embed_np.shape, pos_embed_np, work_np_dtype, work_trt_dtype
        )

    # ALiBi slopes + cache-slot positions for multi-row mask augmentation.
    alibi_slopes_tensor: trt.ITensor | None = None
    alibi_cache_positions_fp32: trt.ITensor | None = None
    if position_type == "alibi":
        alibi_slopes_np = graph_ops.compute_alibi_slopes(num_heads) * float(alibi_bias_scale)
        # Slopes live as fp32 so the (key_pos - q_pos) math stays in fp32;
        # add_alibi_mask_4d casts the final bias to work_trt_dtype before adding
        # to the additive mask.
        alibi_slopes_tensor = graph_ops.add_constant(
            network, (num_heads, 1, 1), alibi_slopes_np.reshape(num_heads, 1, 1), dtype=np.float32
        )
        # Cache slot k (for k in [0, max_cache_length)) holds the K/V at
        # position k. The current step's K/V live in slots
        # [max_cache_length, max_cache_length + Sq) and their positions come
        # from position_id at runtime, so we only pre-build the cache half.
        alibi_cache_positions_fp32 = graph_ops.add_constant(
            network,
            (max_cache_length,),
            np.arange(max_cache_length, dtype=np.float32),
            dtype=np.float32,
        )

    eps_tensor = graph_ops.add_constant(
        network, (1, 1), np.array([[config.rms_norm_eps]], dtype=np.float32), dtype=np.float32
    )
    eps_tensor_per_head = graph_ops.add_constant(
        network, (1, 1, 1), np.array([[[config.rms_norm_eps]]], dtype=np.float32), dtype=np.float32
    )

    # Attention scale.
    attn_scale = (1.0 / np.sqrt(max(head_dim, 1))) if scale_attn_weights else 1.0

    matmul = _make_matmul_fn(network, work_np_dtype, quant_ctx)

    # ---- Embedding -------------------------------------------------------
    emb = network.add_gather(embedding_table, token_id, 0)
    hidden_state = emb.get_output(0)  # (Sq, hidden)

    if position_type == "learned" and position_embed_table is not None:
        pos_gather = network.add_gather(position_embed_table, position_id, 0)
        pos_add = network.add_elementwise(
            hidden_state, pos_gather.get_output(0), trt.ElementWiseOperation.SUM
        )
        hidden_state = pos_add.get_output(0)

    # Make sure the main hidden stream is in the requested runtime dtype
    # before entering the layer stack (BF16 mode stores fp16 constants).
    if hidden_state.dtype != work_trt_dtype:
        hidden_state = network.add_cast(hidden_state, work_trt_dtype).get_output(0)

    # Optional embedding LayerNorm (Bloom).
    embed_norm = weights.get("embedding_norm")
    if embed_norm is not None:
        embed_norm_beta = weights.get("embedding_norm_beta", np.zeros(hidden, dtype=np.float32))
        hidden_state = _norm_multi(
            network,
            hidden_state,
            hidden,
            embed_norm,
            embed_norm_beta,
            eps_tensor,
            "layernorm",
            work_np_dtype,
        )

    # The native cache path shares one explicit BOOL mask across every layer.
    # The dense-mask path uses an additive-mask graph.
    mask_4d: trt.ITensor | None
    if native_kv_cache:
        mask_4d = None
    elif position_type == "alibi":
        assert attention_mask_work is not None
        mask_4d = graph_ops.add_alibi_mask_4d(
            network,
            attention_mask_work,
            position_id,
            alibi_slopes_tensor,
            alibi_cache_positions_fp32,
            num_heads,
            target_dtype=work_trt_dtype,
        )
    else:
        assert attention_mask_work is not None
        mask_4d = graph_ops.add_2d_mask_to_4d(network, attention_mask_work)

    native_attention_masks = None
    if native_kv_cache:
        assert cache_write_indices is not None
        assert key_value_lengths is not None
        native_attention_masks = add_active_prefix_causal_masks(
            network,
            token_id,
            cache_write_indices,
            key_value_lengths,
            max_cache_length,
            key_positions=key_positions,
        )

    present_k_outs: list[trt.ITensor] = []
    present_v_outs: list[trt.ITensor] = []

    for layer_idx in range(num_layers):
        prefix = f"layer.{layer_idx}"

        # Pre-attention norm.
        normed = _norm_multi(
            network,
            hidden_state,
            hidden,
            weights[f"{prefix}.input_norm"],
            weights.get(f"{prefix}.input_norm_beta"),
            eps_tensor,
            norm_type,
            work_np_dtype,
        )

        # Q / K / V projections.
        q = matmul(normed, hidden, attention_size, weights[f"{prefix}.w_q"], f"{prefix}.w_q")
        k = matmul(normed, hidden, kv_attention_size, weights[f"{prefix}.w_k"], f"{prefix}.w_k")
        v = matmul(normed, hidden, kv_attention_size, weights[f"{prefix}.w_v"], f"{prefix}.w_v")

        # Optional QKV biases (Qwen2 / GPT-2 / OPT / Bloom / Falcon / etc.).
        q_bias = weights.get(f"{prefix}.q_bias")
        if q_bias is not None:
            q = graph_ops.add_bias_sum(network, q, attention_size, q_bias, dtype=work_np_dtype)
        k_bias = weights.get(f"{prefix}.k_bias")
        if k_bias is not None:
            k = graph_ops.add_bias_sum(network, k, kv_attention_size, k_bias, dtype=work_np_dtype)
        v_bias = weights.get(f"{prefix}.v_bias")
        if v_bias is not None:
            v = graph_ops.add_bias_sum(network, v, kv_attention_size, v_bias, dtype=work_np_dtype)

        # Optional per-head q/k norm (Qwen3).
        q_norm = weights.get(f"{prefix}.q_norm")
        if q_norm is not None:
            q = graph_ops.add_rms_norm_per_head(
                network,
                q,
                num_heads,
                head_dim,
                q_norm,
                eps_tensor_per_head,
                dtype=work_np_dtype,
                sequence_length=None,
            )
        k_norm = weights.get(f"{prefix}.k_norm")
        if k_norm is not None:
            k = graph_ops.add_rms_norm_per_head(
                network,
                k,
                num_kv_heads,
                head_dim,
                k_norm,
                eps_tensor_per_head,
                dtype=work_np_dtype,
                sequence_length=None,
            )

        # Position embedding (RoPE only; learned was applied above and ALiBi
        # is added into the attention mask).
        if position_type == "rope":
            q = graph_ops.add_apply_rope_native(
                network,
                q,
                num_heads,
                head_dim,
                cos_half_table,
                sin_half_table,
                rope_position_id,
                rotary_embedding_dim,
                interleaved_rope,
                sequence_length=None,
            )
            k = graph_ops.add_apply_rope_native(
                network,
                k,
                num_kv_heads,
                head_dim,
                cos_half_table,
                sin_half_table,
                rope_position_id,
                rotary_embedding_dim,
                interleaved_rope,
                sequence_length=None,
            )

        from .prepared_quantization import quantize_cache_value
        if not packed_cache and f"{prefix}.kv_k_scale" in weights:
            k = quantize_cache_value(network, k, weights[f"{prefix}.kv_k_scale"])
            v = quantize_cache_value(network, v, weights[f"{prefix}.kv_v_scale"])

        if single_forward:
            context = graph_ops.add_attention_from_rows(
                network, q, k, v, num_heads=num_heads, head_dim=head_dim,
                num_kv_heads=num_kv_heads, q_seq=None, kv_seq=None,
                causal=False, mask=mask_4d, scale=attn_scale, tag=f"{prefix}.attn",
            )
        elif native_kv_cache:
            assert cache_write_indices is not None
            assert native_attention_masks is not None
            native_attention = graph_ops.add_native_kv_cache_attention_from_rows(
                network,
                q,
                k,
                v,
                cache_k_inputs[layer_idx],
                cache_v_inputs[layer_idx],
                cache_write_indices,
                native_attention_masks,
                key_positions=key_positions,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                q_seq=None,
                scale=attn_scale,
                tag=f"{prefix}.attn",
            )
            context = native_attention["context"]
            present_k_outs.append(native_attention["present_k"])
            present_v_outs.append(native_attention["present_v"])
        else:
            # Fixed-Sq contract: export only this step's raw K/V and materialize
            # cache + update with concatenation for attention.
            past_k, past_v = cache_k_inputs[layer_idx], cache_v_inputs[layer_idx]
            if packed_cache:
                from .prepared_quantization import packed_cache_rows

                present_k, past_k, k = packed_cache_rows(
                    network, k, past_k, weights[f"{prefix}.kv_k_scale"]
                )
                present_v, past_v, v = packed_cache_rows(
                    network, v, past_v, weights[f"{prefix}.kv_v_scale"]
                )
            else:
                present_k, present_v = k, v
            present_k_outs.append(present_k)
            present_v_outs.append(present_v)
            all_k_cat = network.add_concatenation([past_k, k])
            all_k_cat.axis = 0
            all_v_cat = network.add_concatenation([past_v, v])
            all_v_cat.axis = 0
            context = graph_ops.add_attention_from_rows(
                network,
                q,
                all_k_cat.get_output(0),
                all_v_cat.get_output(0),
                num_heads=num_heads,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                q_seq=None,
                kv_seq=None,
                causal=False,
                mask=mask_4d,
                scale=attn_scale,
                tag=f"{prefix}.attn",
            )

        attn_out = matmul(
            context, attention_size, hidden, weights[f"{prefix}.w_o"], f"{prefix}.w_o"
        )
        o_bias = weights.get(f"{prefix}.o_bias")
        if o_bias is not None:
            attn_out = graph_ops.add_bias_sum(
                network, attn_out, hidden, o_bias, dtype=work_np_dtype
            )

        # Residual structure: parallel (GPT-NeoX / CodeGen / Falcon-3) vs
        # sequential (everything else).
        if parallel_residual:
            post_attn_norm_w = weights.get(f"{prefix}.post_attn_norm")
            if post_attn_norm_w is not None:
                norm2 = _norm_multi(
                    network,
                    hidden_state,
                    hidden,
                    post_attn_norm_w,
                    weights.get(f"{prefix}.post_attn_norm_beta"),
                    eps_tensor,
                    norm_type,
                    work_np_dtype,
                )
            else:
                norm2 = normed
        else:
            residual1 = network.add_elementwise(
                hidden_state, attn_out, trt.ElementWiseOperation.SUM
            )
            norm2 = _norm_multi(
                network,
                residual1.get_output(0),
                hidden,
                weights[f"{prefix}.post_attn_norm"],
                weights.get(f"{prefix}.post_attn_norm_beta"),
                eps_tensor,
                norm_type,
                work_np_dtype,
            )

        # MLP — SwiGLU (Llama-style) or GeluFC (GPT-2-style).
        if mlp_type == "gelu_fc":
            mlp_out = _gelu_fc_mlp(
                network,
                norm2,
                matmul=matmul,
                weights=weights,
                prefix=prefix,
                hidden=hidden,
                mlp_size=mlp_size,
                activation=activation,
                work_np_dtype=work_np_dtype,
            )
        else:
            mlp_out = _swiglu_mlp(
                network,
                norm2,
                matmul=matmul,
                weights=weights,
                prefix=prefix,
                hidden=hidden,
                mlp_size=mlp_size,
            )

        # Final residual.
        if parallel_residual:
            sum_attn = network.add_elementwise(hidden_state, attn_out, trt.ElementWiseOperation.SUM)
            residual2 = network.add_elementwise(
                sum_attn.get_output(0), mlp_out, trt.ElementWiseOperation.SUM
            )
        else:
            residual2 = network.add_elementwise(
                residual1.get_output(0), mlp_out, trt.ElementWiseOperation.SUM
            )
        hidden_state = residual2.get_output(0)

    # ---- Final norm + LM head -------------------------------------------
    final_norm = weights.get("final_norm")
    if final_norm is not None and len(final_norm) > 0:
        hidden_state = _norm_multi(
            network,
            hidden_state,
            hidden,
            final_norm,
            weights.get("final_norm_beta"),
            eps_tensor,
            norm_type,
            work_np_dtype,
        )

    # Generation uses only the LAST prompt token's logits for its next-token sample,
    # so slice hidden_state from (Sq, hidden) to (1, hidden) before the LM
    # head. This keeps the output contract identical to the single-token
    # engine (logits shape = (1, vocab)) under both profiles and avoids
    # computing (Sq - 1) redundant vocab-sized matmul rows during prefill.
    last_hidden = hidden_state
    if not single_forward:
        shape_t = network.add_shape(hidden_state).get_output(0)  # [2] int64
        one_hidden = graph_ops.add_constant(
            network, (2,), np.array([1, hidden], dtype=np.int64), dtype=np.int64
        )
        start_sub = network.add_elementwise(shape_t, one_hidden, trt.ElementWiseOperation.SUB)
        start_t = start_sub.get_output(0)  # [Sq - 1, 0]
        size_t = graph_ops.add_constant(
            network, (2,), np.array([1, hidden], dtype=np.int64), dtype=np.int64
        )
        slicer = network.add_slice(hidden_state, start=(0, 0), shape=(0, 0), stride=(1, 1))
        slicer.set_input(1, start_t)
        slicer.set_input(2, size_t)
        last_hidden = slicer.get_output(0)

    out_vocab = weights["w_out"].shape[1] if isinstance(weights["w_out"], np.ndarray) else vocab
    logits = graph_ops.add_matmul_rhs_constant(
        network, last_hidden, hidden, out_vocab, weights["w_out"], dtype=work_np_dtype
    )
    lm_bias = weights.get("lm_head_bias")
    if lm_bias is not None:
        logits = graph_ops.add_bias_sum(network, logits, out_vocab, lm_bias, dtype=work_np_dtype)
    else:
        zero_bias = np.zeros(out_vocab, dtype=work_np_dtype)
        logits = graph_ops.add_bias_sum(network, logits, out_vocab, zero_bias, dtype=work_np_dtype)

    if work_trt_dtype != trt.float32:
        logits = network.add_cast(logits, trt.float32).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)

    for i in range(0 if single_forward else num_layers):
        pk = present_k_outs[i]
        pv = present_v_outs[i]
        pk.name = graph_ops.layer_tensor_name("present_k", i)
        pv.name = graph_ops.layer_tensor_name("present_v", i)
        network.mark_output(pk)
        network.mark_output(pv)

    if verbose:
        mode_label = "prefill-profile" if profile_mode == "prefill" else "dual-profile"
        print(
            f"[trtmc build] Building {mode_label} engine "
            f"(layers={num_layers}, hidden={hidden}, attn={attention_size}, "
            f"kv={kv_attention_size}, "
            f"mlp={mlp_size}, cache={max_cache_length}, "
            f"opt_prefill={opt_prefill_length}, max_prefill={max_prefill_length}, "
            f"norm={norm_type}, mlp_type={mlp_type}, pos={position_type}, "
            f"precision={precision}) ...",
            file=sys.stderr,
        )

    plan = builder.build_serialized_network(network, trt_config)
    if plan is None:
        raise RuntimeError("dual-profile decoder engine build failed")
    return bytes(plan)
