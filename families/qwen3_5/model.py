# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 family plugin -- Hybrid Gated DeltaNet + self-attention decoder.

Qwen3.5 uses a heterogeneous layer stack with two layer types defined by
text_config.layer_types (list of strings):
  "linear" = Gated DeltaNet layer (linear attention with delta rule)
  "FULL"   = Standard self-attention layer (GQA, partial RoPE, output gating)

Qwen3.5-9B: 32 layers (24 DeltaNet "linear" + 8 self-attention "FULL").
FULL layers appear every 4th layer (indices 3, 7, 11, ...).

Key architecture details:

  DeltaNet layers (24 layers):
    - in_proj_qkv -> conv1d step -> SiLU -> split Q[nkv×dim], K[nkv×dim], V[nheads×dim]
    - L2-norm Q and K
    - keep compact Q,K from num_kv_heads -> num_heads
    - Delta rule state update: state [nheads, head_dim, head_dim]
    - Gated RMSNorm with separate gate projection (in_proj_z)
    - Decay: -exp(A_log) * softplus(a_proj(x) + dt_bias) per head
    - Beta (write strength): sigmoid(b_proj(x)) per head

  Full attention layers (8 layers):
    - q_proj [2*attn_size, hidden] -> split query + gate
    - QK-norm with (1+weight) centering
    - Partial RoPE (partial_rotary_factor=0.25, 64 of 256 dims)
    - KV cache + scaled dot-product attention
    - Output gating: attn_out * sigmoid(gate)

Weight key mapping (HF -> engine):
  model.language_model.embed_tokens.weight               -> embedding
  model.language_model.layers.{i}.input_layernorm.weight  -> layer.{i}.input_norm
  --- DeltaNet (linear) layers ---
  model.language_model.layers.{i}.linear_attn.in_proj.weight      -> deltanet_in_proj_qkv
  model.language_model.layers.{i}.linear_attn.g_proj.weight       -> deltanet_z_proj (gate)
  model.language_model.layers.{i}.linear_attn.a_proj.weight       -> deltanet_a_proj (decay)
  model.language_model.layers.{i}.linear_attn.b_proj.weight       -> deltanet_b_proj (beta)
  model.language_model.layers.{i}.linear_attn.A_log               -> A
  model.language_model.layers.{i}.linear_attn.dt_bias             -> dt_bias
  model.language_model.layers.{i}.linear_attn.conv1d.weight/bias  -> conv1d
  model.language_model.layers.{i}.linear_attn.norm.weight         -> deltanet_norm
  model.language_model.layers.{i}.linear_attn.o_proj.weight       -> deltanet_out_proj
  --- Full attention layers ---
  model.language_model.layers.{i}.self_attn.q_proj.weight         -> split: w_q + w_gate_attn
  model.language_model.layers.{i}.self_attn.k_proj.weight         -> w_k (keep compacted)
  model.language_model.layers.{i}.self_attn.v_proj.weight         -> w_v (keep compacted)
  model.language_model.layers.{i}.self_attn.o_proj.weight         -> w_o
  model.language_model.layers.{i}.self_attn.q_norm.weight         -> q_norm ((1+w) tiled)
  model.language_model.layers.{i}.self_attn.k_norm.weight         -> k_norm ((1+w) tiled)
  --- SwiGLU MLP (both layer types) ---
  model.language_model.layers.{i}.mlp.gate_proj.weight            -> w_gate
  model.language_model.layers.{i}.mlp.up_proj.weight              -> w_up
  model.language_model.layers.{i}.mlp.down_proj.weight            -> w_down
  model.language_model.layers.{i}.post_attention_layernorm.weight  -> post_attn_norm
  --- Final ---
  model.language_model.norm.weight                                -> final_norm
  lm_head.weight                                                  -> w_lm_head
"""

from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tensorrt as trt

from .config import ModelConfig
from .checkpoint_mapper import (
    WeightDict,
    _open_safetensors,
    _load_tensor,
    _has_tensor,
    _transpose_2d,
)
from .quantization import (
    Qwen35QuantContext,
    calibrate_qwen35,
    is_nvfp4_checkpoint,
)
from . import graph_ops
from . import graph_blocks
from . import deltanet_rows
from . import native_kernels
from .parallel import add_all_reduce_sum, broadcast_from_rank0
from .prepared_quantization import (
    PreparedLinear, load_fp8_kv_scales, load_projection, prepared_format, prepare_fp8_cache,
)


# Prefill engine rows; the pure-TRT chunked delta rule pads its solve to this size.
PREFILL_MAX_TOKENS = deltanet_rows.SOLVE_ROWS
PREFILL_OPT_TOKENS = 32
# Dynamic GDN BYOK dual-profile prefill chunk ceiling (unbounded by SOLVE_ROWS).
DYNAMIC_PREFILL_MAX_TOKENS = 1024
DYNAMIC_PREFILL_OPT_TOKENS = 512


def _projection_matmul(network, dtype):
    """Use the same original/prepared projections in target and draft graphs."""
    def matmul(lhs, lhs_width, rhs_width, rhs_weights, _name):
        return graph_ops.add_matmul_rhs_constant(network, lhs, lhs_width, rhs_width, rhs_weights, dtype=dtype)
    return matmul


def _parse_layer_types(raw_types: list[str]) -> list[str]:
    """Normalize layer type strings to 'deltanet' or 'attention'."""
    mapping = {
        "linear": "deltanet",
        "linear_attention": "deltanet",
        "full": "attention",
        "full_attention": "attention",
    }
    return [mapping.get(t.lower(), t.lower()) for t in raw_types]


def _shape_only(in_features: int, out_features: int) -> np.ndarray:
    """Zero-stride placeholder with the shape of a projection that is never loaded.

    The quantized graph takes the checkpoint's packed bytes from the quantization
    context, so the full-precision weight is not read.
    """
    return np.broadcast_to(np.zeros((), dtype=np.float16), (in_features, out_features))


def _load_projection(
    readers,
    hf_key: str,
    name: str,
    quant_ctx: Qwen35QuantContext | None,
    in_features: int,
    out_features: int,
) -> np.ndarray | PreparedLinear:
    """Load one projection as ``[in, out]``, or a placeholder when it is quantized."""
    if quant_ctx is not None and quant_ctx.should_quantize(name):
        return _shape_only(in_features, out_features)
    return load_projection(readers, hf_key.removesuffix(".weight"))


def _projection(network, x, in_features, out_features, weights, key, *, dtype, quant_ctx):
    """Projection matmul: the quantized Q/DQ graph when ``key`` is quantized, else constant."""
    if quant_ctx is not None:
        return quant_ctx.maybe_quantized_matmul(
            network, x, in_features, out_features, weights[key], key, dtype=dtype
        )
    return graph_ops.add_matmul_rhs_constant(
        network, x, in_features, out_features, weights[key], dtype=dtype
    )


def _prepare_runtime_inputs(
    network,
    work_trt_dtype,
    attention_mask,
    conv_state_inputs,
    ssm_state_inputs,
    cache_k_inputs,
    cache_v_inputs,
):
    """Cast storage tensors while preserving DeltaNet recurrence in FP32."""
    if work_trt_dtype == trt.float32:
        return (
            attention_mask,
            conv_state_inputs,
            ssm_state_inputs,
            cache_k_inputs,
            cache_v_inputs,
        )

    def cast_all(tensors):
        return [tensor if tensor.dtype in (trt.fp8, work_trt_dtype) else
                network.add_cast(tensor, work_trt_dtype).get_output(0) for tensor in tensors]

    return (
        None if attention_mask is None else network.add_cast(attention_mask, work_trt_dtype).get_output(0),
        cast_all(conv_state_inputs),
        # HF keeps the DeltaNet recurrent state in FP32. Never quantize this
        # persistent input before the per-token recurrence.
        ssm_state_inputs,
        cast_all(cache_k_inputs),
        cast_all(cache_v_inputs),
    )


if TYPE_CHECKING:
    from .build_request import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _Qwen35Model:
    def load_weights(
        self,
        model_dir: str,
        config: ModelConfig,
        quant_ctx: Qwen35QuantContext | None = None,
        *,
        readers=None,
        compact_fp16: bool = False,
    ) -> WeightDict:
        if compact_fp16 and (config.raw.get("_resolved_build_precision") != "fp16"
                             or config.raw.get("_fp32_layers")):
            raise ValueError("Compact FP16 projection storage requires FP16 without layer overrides")
        model_dir_path = Path(model_dir)
        if readers is None:
            readers = _open_safetensors(model_dir_path, prepared=bool(config.raw.get("_prepared_quantization")))

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        raw = config.raw

        # Text config may be nested under text_config
        text_cfg = raw.get("text_config", raw)

        # Parse layer types
        raw_layer_types = text_cfg.get("layer_types", ["linear"] * num_layers)
        layer_types = _parse_layer_types(raw_layer_types)
        assert len(layer_types) == num_layers, (
            f"layer_types length {len(layer_types)} != num_hidden_layers {num_layers}"
        )

        # Full attention dimensions
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim
        attn_size = num_heads * head_dim
        kv_size = num_kv_heads * head_dim

        # DeltaNet dimensions (from text_config linear_* fields)
        deltanet_num_heads = text_cfg.get("linear_num_value_heads", 32)
        deltanet_num_kv_heads = text_cfg.get("linear_num_key_heads", 16)
        deltanet_head_dim = text_cfg.get(
            "linear_value_head_dim", text_cfg.get("linear_key_head_dim", 128)
        )
        d_inner = deltanet_num_heads * deltanet_head_dim
        deltanet_qk_dim = deltanet_num_kv_heads * deltanet_head_dim
        conv_dim = deltanet_qk_dim + deltanet_qk_dim + d_inner  # Q + K + V
        d_conv = text_cfg.get("linear_conv_kernel_dim", 4)

        # MLP dimensions
        mlp_size = config.intermediate_size

        # RoPE config for full attention layers
        # rope_parameters may be nested in text_config
        rope_params = text_cfg.get("rope_parameters", {})
        partial_rotary_factor = rope_params.get(
            "partial_rotary_factor", text_cfg.get("partial_rotary_factor", 0.25)
        )
        rope_theta = rope_params.get("rope_theta", text_cfg.get("rope_theta", config.rope_theta))

        weights = WeightDict()
        weights.update(load_fp8_kv_scales(readers, layer_types))

        # Embedding
        embed_key = "model.language_model.embed_tokens.weight"
        if not _has_tensor(readers, embed_key):
            embed_key = "model.embed_tokens.weight"
        embedding = _load_tensor(readers, embed_key)
        assert embedding.shape == (vocab, hidden), (
            f"Embedding shape {embedding.shape} != ({vocab}, {hidden})"
        )
        weights["embedding"] = embedding.astype(np.float16 if compact_fp16 else np.float32)

        deltanet_count = 0
        attn_count = 0

        for layer_idx in range(num_layers):
            lt = layer_types[layer_idx]
            prefix = f"layer.{layer_idx}"
            hf_prefix = f"model.language_model.layers.{layer_idx}"

            # Input layernorm (all layer types)
            # Qwen3.5 uses (1+weight) centering in RMSNorm
            norm_key = f"{hf_prefix}.input_layernorm.weight"
            if _has_tensor(readers, norm_key):
                weights[f"{prefix}.input_norm"] = 1.0 + _load_tensor(readers, norm_key).astype(
                    np.float32
                )
            else:
                weights[f"{prefix}.input_norm"] = np.ones(hidden, dtype=np.float32)

            # Post-attention layernorm (all layer types)
            post_norm_key = f"{hf_prefix}.post_attention_layernorm.weight"
            if _has_tensor(readers, post_norm_key):
                weights[f"{prefix}.post_attn_norm"] = 1.0 + _load_tensor(
                    readers, post_norm_key
                ).astype(np.float32)
            else:
                weights[f"{prefix}.post_attn_norm"] = np.ones(hidden, dtype=np.float32)

            if lt == "deltanet":
                self._load_deltanet_weights(
                    readers,
                    weights,
                    prefix,
                    hf_prefix,
                    hidden,
                    d_inner,
                    conv_dim,
                    d_conv,
                    deltanet_num_heads,
                    deltanet_num_kv_heads,
                    deltanet_head_dim,
                    quant_ctx,
                )
                deltanet_count += 1

            elif lt == "attention":
                self._load_attention_weights(
                    readers,
                    weights,
                    prefix,
                    hf_prefix,
                    hidden,
                    attn_size,
                    kv_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    quant_ctx,
                )
                attn_count += 1

            # SwiGLU MLP (all layer types)
            self._load_mlp_weights(
                readers, weights, prefix, hf_prefix, hidden, mlp_size, quant_ctx
            )
            if compact_fp16:
                # These projection/conv constants are already consumed as FP16.
                # Keep norms, decay and recurrent-state parameters in FP32.
                for name, value in list(weights.items()):
                    if name.startswith(prefix + ".") and isinstance(value, np.ndarray) and value.ndim == 2:
                        weights[name] = value.astype(np.float16)

        # Final norm (also uses (1+weight) centering)
        final_norm_key = "model.language_model.norm.weight"
        if not _has_tensor(readers, final_norm_key):
            final_norm_key = "model.norm.weight"
        if _has_tensor(readers, final_norm_key):
            weights["final_norm"] = 1.0 + _load_tensor(readers, final_norm_key).astype(np.float32)
        else:
            weights["final_norm"] = np.ones(hidden, dtype=np.float32)

        # LM head
        lm_head_key = "lm_head.weight"
        if _has_tensor(readers, lm_head_key):
            weights["w_lm_head"] = load_projection(readers, "lm_head")
        else:
            weights["w_lm_head"] = _transpose_2d(embedding.copy(), "embedding_tied")

        if compact_fp16 and isinstance(weights["w_lm_head"], np.ndarray):
            weights["w_lm_head"] = weights["w_lm_head"].astype(np.float16)

        # Metadata for engine builder
        weights["_layer_types"] = layer_types
        weights["_d_inner"] = d_inner
        weights["_d_conv"] = d_conv
        weights["_conv_dim"] = conv_dim
        weights["_deltanet_num_heads"] = deltanet_num_heads
        weights["_deltanet_num_kv_heads"] = deltanet_num_kv_heads
        weights["_deltanet_head_dim"] = deltanet_head_dim
        weights["_num_mamba_layers"] = deltanet_count
        weights["_num_attention_layers"] = attn_count
        weights["_attn_size"] = attn_size
        weights["_mlp_size"] = mlp_size
        weights["_partial_rotary_factor"] = partial_rotary_factor
        weights["_rope_theta"] = rope_theta

        return weights

    def _load_deltanet_weights(
        self,
        readers,
        weights,
        prefix,
        hf_prefix,
        hidden,
        d_inner,
        conv_dim,
        d_conv,
        num_heads,
        num_kv_heads,
        head_dim,
        quant_ctx=None,
    ):
        """Load DeltaNet (linear attention) layer weights."""
        attn_prefix = f"{hf_prefix}.linear_attn"

        # in_proj_qkv (QKV combined): [conv_dim, hidden] -> transpose
        weights[f"{prefix}.deltanet_in_proj_qkv"] = _load_projection(
            readers, f"{attn_prefix}.in_proj_qkv.weight", f"{prefix}.deltanet_in_proj_qkv", quant_ctx, hidden, conv_dim
        )

        # Gate projection (z): [d_inner, hidden] -> transpose
        weights[f"{prefix}.deltanet_z_proj"] = _load_projection(
            readers, f"{attn_prefix}.in_proj_z.weight", f"{prefix}.deltanet_z_proj", quant_ctx, hidden, d_inner
        )

        # Decay projection (a): [num_heads, hidden] -> transpose
        weights[f"{prefix}.deltanet_a_proj"] = _load_projection(
            readers, f"{attn_prefix}.in_proj_a.weight", f"{prefix}.deltanet_a_proj", quant_ctx, hidden, num_heads
        )

        # Beta projection (b): [num_heads, hidden] -> transpose
        weights[f"{prefix}.deltanet_b_proj"] = _load_projection(
            readers, f"{attn_prefix}.in_proj_b.weight", f"{prefix}.deltanet_b_proj", quant_ctx, hidden, num_heads
        )

        # A_log: [num_heads] -> precompute -exp(A_log)
        A_log = _load_tensor(readers, f"{attn_prefix}.A_log")
        weights[f"{prefix}.A"] = -np.exp(A_log.astype(np.float32))

        # dt_bias: [num_heads]
        dt_bias = _load_tensor(readers, f"{attn_prefix}.dt_bias")
        weights[f"{prefix}.dt_bias"] = dt_bias.astype(np.float32)

        # conv1d: [conv_dim, 1, d_conv] -> reshape to [conv_dim, d_conv]
        conv_w = _load_tensor(readers, f"{attn_prefix}.conv1d.weight")
        weights[f"{prefix}.conv1d_weight"] = conv_w.reshape(conv_dim, d_conv).astype(np.float32)

        conv_b_key = f"{attn_prefix}.conv1d.bias"
        if _has_tensor(readers, conv_b_key):
            weights[f"{prefix}.conv1d_bias"] = _load_tensor(readers, conv_b_key).astype(np.float32)
        else:
            weights[f"{prefix}.conv1d_bias"] = np.zeros(conv_dim, dtype=np.float32)

        # Gated RMSNorm weight: [head_dim] -> tile to [d_inner]
        norm_key = f"{attn_prefix}.norm.weight"
        if _has_tensor(readers, norm_key):
            norm_raw = _load_tensor(readers, norm_key).astype(np.float32)
            # If weight is per-head (head_dim), tile to d_inner
            if norm_raw.shape[0] == head_dim and head_dim < d_inner:
                norm_raw = np.tile(norm_raw, num_heads)
            weights[f"{prefix}.deltanet_norm"] = norm_raw
        else:
            weights[f"{prefix}.deltanet_norm"] = np.ones(d_inner, dtype=np.float32)

        # Output projection: [hidden, d_inner] -> transpose
        weights[f"{prefix}.deltanet_out_proj"] = _load_projection(
            readers, f"{attn_prefix}.out_proj.weight", f"{prefix}.deltanet_out_proj", quant_ctx, d_inner, hidden
        )

    def _load_attention_weights(
        self,
        readers,
        weights,
        prefix,
        hf_prefix,
        hidden,
        attn_size,
        kv_size,
        num_heads,
        num_kv_heads,
        head_dim,
        quant_ctx=None,
    ):
        """Load full self-attention layer weights."""
        attn_prefix = f"{hf_prefix}.self_attn"

        if quant_ctx is not None and quant_ctx.should_quantize(f"{prefix}.w_q"):
            weights[f"{prefix}.w_q"] = _shape_only(hidden, attn_size)
            weights[f"{prefix}.w_gate_attn"] = _shape_only(hidden, attn_size)
        else:
            # q_proj: [2*attn_size, hidden] -> split per head into query + gate
            # HF does: q_proj(x).view(B, seq, num_heads, 2*head_dim).chunk(2, dim=-1)
            # This interleaves: for each head, first head_dim dims are query, next are gate
            query_gate = load_projection(readers, f"{attn_prefix}.q_proj")
            rows = np.arange(2 * attn_size).reshape(num_heads, 2 * head_dim)
            for destination, indices in (("w_q", rows[:, :head_dim].reshape(-1)),
                                         ("w_gate_attn", rows[:, head_dim:].reshape(-1))):
                weights[f"{prefix}.{destination}"] = (
                    query_gate.select_outputs(indices) if isinstance(query_gate, PreparedLinear)
                    else np.ascontiguousarray(query_gate[:, indices])
                )
        # k_proj: [kv_size, hidden] -> keep compact
        weights[f"{prefix}.w_k"] = _load_projection(
            readers, f"{attn_prefix}.k_proj.weight", f"{prefix}.w_k", quant_ctx, hidden, kv_size
        )

        # v_proj: [kv_size, hidden] -> keep compact
        weights[f"{prefix}.w_v"] = _load_projection(
            readers, f"{attn_prefix}.v_proj.weight", f"{prefix}.w_v", quant_ctx, hidden, kv_size
        )

        # o_proj: [hidden, attn_size] -> transpose
        weights[f"{prefix}.w_o"] = _load_projection(
            readers, f"{attn_prefix}.o_proj.weight", f"{prefix}.w_o", quant_ctx, attn_size, hidden
        )

        # QK-norm with (1+weight) centering, tiled to num_heads
        q_norm_key = f"{attn_prefix}.q_norm.weight"
        if _has_tensor(readers, q_norm_key):
            q_norm_raw = _load_tensor(readers, q_norm_key).astype(np.float32)
            q_norm_centered = 1.0 + q_norm_raw  # (1+weight) centering
            weights[f"{prefix}.q_norm"] = np.tile(q_norm_centered, num_heads)
        k_norm_key = f"{attn_prefix}.k_norm.weight"
        if _has_tensor(readers, k_norm_key):
            k_norm_raw = _load_tensor(readers, k_norm_key).astype(np.float32)
            k_norm_centered = 1.0 + k_norm_raw
            weights[f"{prefix}.k_norm"] = np.tile(k_norm_centered, num_kv_heads)

    def _load_mlp_weights(
        self,
        readers,
        weights,
        prefix,
        hf_prefix,
        hidden,
        mlp_size,
        quant_ctx=None,
    ):
        """Load SwiGLU MLP weights."""
        gate_key = f"{hf_prefix}.mlp.gate_proj.weight"
        up_key = f"{hf_prefix}.mlp.up_proj.weight"
        down_key = f"{hf_prefix}.mlp.down_proj.weight"

        if _has_tensor(readers, gate_key):
            weights[f"{prefix}.w_gate"] = _load_projection(
                readers, gate_key, f"{prefix}.w_gate", quant_ctx, hidden, mlp_size
            )
            weights[f"{prefix}.w_up"] = _load_projection(
                readers, up_key, f"{prefix}.w_up", quant_ctx, hidden, mlp_size
            )
            weights[f"{prefix}.w_down"] = _load_projection(
                readers, down_key, f"{prefix}.w_down", quant_ctx, mlp_size, hidden
            )

    def build_engine(
        self,
        config: ModelConfig,
        weights: WeightDict,
        max_cache_length: int,
        *,
        precision: str = "fp32",
        verbose: bool = False,
        debug_layer_outputs: bool = False,
        quant_ctx: Qwen35QuantContext | None = None,
        media_inputs: bool = False,
        export_hidden_state: bool = False,
        feature_layers: tuple[int, ...] = (),
        prefill_rows: int | None = None,
        dual_profile: bool = False,
        dynamic_gdn: bool = False,
        native_kv: bool = False,
    ) -> memoryview:
        """Build hybrid TRT engine with DeltaNet + attention layers.

        ``prefill_rows`` builds a dynamic multi-token engine: ``S`` token rows
        with profile ``1..prefill_rows``. When ``dual_profile=True``, a second
        profile with ``T=1`` is added for single-row decoding in the same engine.
        When ``dynamic_gdn=True``, DeltaNet layers use the TVM-FFI BYOK dynamic
        GDN kernel without the ``PREFILL_MAX_TOKENS`` solve cap. When
        ``native_kv=True``, attention layers update head-major KV caches in
        place via ``IKVCacheUpdateLayer`` and read only ``kv_len`` filled rows.
        """
        if dual_profile and prefill_rows is None:
            raise ValueError("Qwen3.5 dual_profile requires prefill_rows")
        if prefill_rows is not None and (export_hidden_state or feature_layers):
            raise NotImplementedError("Qwen3.5 prefill engines have no MTP or draft features")
        if prefill_rows is not None and not dynamic_gdn and not 1 <= prefill_rows <= PREFILL_MAX_TOKENS:
            raise ValueError(f"Qwen3.5 prefill_rows must be in 1..{PREFILL_MAX_TOKENS}")
        if prefill_rows is not None and prefill_rows < 1:
            raise ValueError("Qwen3.5 prefill_rows must be positive")
        if native_kv and (media_inputs or weights.get("_fp8_kv_cache", False)):
            raise ValueError("Qwen3.5 native_kv is not compatible with media attention or FP8 KV cache")
        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        if (len(set(feature_layers)) != len(feature_layers)
                or any(type(i) is not int or not 0 <= i < num_layers for i in feature_layers)):
            raise ValueError("Qwen3.5 draft feature layers must be unique valid decoder indices")
        if feature_layers and precision != "fp16":
            raise ValueError("Qwen3.5 DFlash features require the admitted FP16 target")
        draft_features = {}

        layer_types: list[str] = weights["_layer_types"]
        d_inner: int = weights["_d_inner"]
        d_conv: int = weights["_d_conv"]
        conv_dim: int = weights["_conv_dim"]
        deltanet_num_heads: int = weights["_deltanet_num_heads"]
        deltanet_num_kv_heads: int = weights["_deltanet_num_kv_heads"]
        deltanet_head_dim: int = weights["_deltanet_head_dim"]
        num_mamba: int = weights["_num_mamba_layers"]
        num_attn: int = weights["_num_attention_layers"]
        attn_size: int = weights["_attn_size"]
        mlp_size: int = weights["_mlp_size"]
        partial_rotary_factor: float = weights["_partial_rotary_factor"]
        if precision == "fp16":
            work_np_dtype, work_trt_dtype = np.float16, trt.float16
        elif precision == "fp32":
            work_np_dtype, work_trt_dtype = np.float32, trt.float32
        else:
            raise ValueError(f"Unsupported Qwen3.5 precision {precision!r}; expected fp32 or fp16")
        requested_fp32_layers = frozenset(
            int(layer) for layer in config.raw.get("_fp32_layers", ())
        )
        invalid_fp32_layers = sorted(
            layer for layer in requested_fp32_layers if layer < 0 or layer >= num_layers
        )
        if invalid_fp32_layers:
            raise ValueError(f"fp32_layers contains out-of-range indices: {invalid_fp32_layers}")

        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = attn_size // num_heads
        kv_attention_size = graph_blocks.infer_kv_attention_size(
            weights, num_kv_heads=num_kv_heads, head_dim=head_dim
        )
        attention_window = max_cache_length + 1

        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        trt_config = builder.create_builder_config()
        trt_config.builder_optimization_level = 1
        if (config.raw.get("_prepared_quantization") == "nvfp4"
                or getattr(quant_ctx, "has_nvfp4_weights", False)):
            trt_config.max_aux_streams = 0
        if quant_ctx is not None:
            # The plan inspector reads kernel names from the engine.
            trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            if quant_ctx.has_fp8_weights:
                # TensorRT's fused gate/up (dual GEMM) kernel fails to compile with
                # scalar-scale FP8 inputs, so the fusion is turned off for FP8 builds.
                trt_config.build_route = "-peep:match_dual_gemm=off"

        # --- Inputs ---
        rows = None if prefill_rows else 1
        row_dim = -1 if prefill_rows else 1
        max_rows = min(prefill_rows, max_cache_length) if prefill_rows else 1
        token_id = network.add_input("token_id", trt.int32, (row_dim,))
        position_id = network.add_input("position_id", trt.int32, (row_dim,))
        attention_mask = None
        cache_write_idx = None
        kv_len = None
        if native_kv:
            cache_write_idx = network.add_input("cache_write_idx", trt.int32, (1,))
            kv_len = network.add_input("kv_len", trt.int32, (1,))
        else:
            attention_mask = network.add_input(
                "attention_mask", trt.float32, (row_dim, -1 if prefill_rows else attention_window)
            )
        profile = None
        decode_profile = None
        if prefill_rows:
            opt_cap = DYNAMIC_PREFILL_OPT_TOKENS if dynamic_gdn else PREFILL_OPT_TOKENS
            opt_rows = min(opt_cap, max_rows)
            profile = builder.create_optimization_profile()
            for name in ("token_id", "position_id"):
                profile.set_shape(name, (1,), (opt_rows,), (max_rows,))
            if not native_kv:
                profile.set_shape(
                    "attention_mask",
                    (1, max_cache_length + 1),
                    (opt_rows, max_cache_length + opt_rows),
                    (max_rows, max_cache_length + max_rows),
                )
            if dual_profile:
                decode_profile = builder.create_optimization_profile()
                for name in ("token_id", "position_id"):
                    decode_profile.set_shape(name, (1,), (1,), (1,))
                if not native_kv:
                    decode_profile.set_shape(
                        "attention_mask",
                        (1, max_cache_length + 1),
                        (1, max_cache_length + 1),
                        (1, max_cache_length + 1),
                    )

        # DeltaNet state inputs (conv + ssm per DeltaNet layer)
        conv_state_inputs = []
        ssm_state_inputs = []
        for mi in range(num_mamba):
            cs = network.add_input(
                graph_ops.layer_tensor_name("conv_state", mi), trt.float32, (conv_dim, d_conv)
            )
            ss = network.add_input(
                graph_ops.layer_tensor_name("ssm_state", mi),
                trt.float32,
                (deltanet_num_heads, deltanet_head_dim, deltanet_head_dim),
            )
            conv_state_inputs.append(cs)
            ssm_state_inputs.append(ss)

        # FP8 cache storage is independent of compute and DeltaNet state.
        cache_trt_dtype = trt.fp8 if weights.get("_fp8_kv_cache", False) else work_trt_dtype
        # Attention KV cache inputs
        cache_k_inputs = []
        cache_v_inputs = []
        cache_shape = (
            (1, num_kv_heads, max_cache_length, head_dim)
            if native_kv
            else (max_cache_length, kv_attention_size)
        )
        for ai in range(num_attn):
            ck = network.add_input(
                graph_ops.layer_tensor_name("cache_k", ai),
                cache_trt_dtype,
                cache_shape,
            )
            cv = network.add_input(
                graph_ops.layer_tensor_name("cache_v", ai),
                cache_trt_dtype,
                cache_shape,
            )
            cache_k_inputs.append(ck)
            cache_v_inputs.append(cv)

        (
            attention_mask,
            conv_state_inputs,
            ssm_state_inputs,
            cache_k_inputs,
            cache_v_inputs,
        ) = _prepare_runtime_inputs(
            network,
            work_trt_dtype,
            attention_mask,
            conv_state_inputs,
            ssm_state_inputs,
            cache_k_inputs,
            cache_v_inputs,
        )

        # --- Shared constants ---
        embedding_table = graph_ops.add_constant(
            network, (vocab, hidden), weights["embedding"], dtype=work_np_dtype
        )
        eps_tensor = graph_ops.add_constant(
            network,
            (1, 1),
            np.array([config.rms_norm_eps], dtype=work_np_dtype),
            dtype=work_np_dtype,
        )

        rope_theta: float = weights["_rope_theta"]
        rotary_embedding_dim = int(head_dim * partial_rotary_factor)

        # RoPE tables for full attention layers (partial rotary)
        cos_half = graph_ops.make_rope_table_half_dim(
            attention_window,
            head_dim,
            rope_theta,
            cosine=True,
            partial_rotary_factor=partial_rotary_factor,
        )
        sin_half = graph_ops.make_rope_table_half_dim(
            attention_window,
            head_dim,
            rope_theta,
            cosine=False,
            partial_rotary_factor=partial_rotary_factor,
        )

        cos_half_tensor = graph_ops.add_constant(
            network, cos_half.shape, cos_half, dtype=work_np_dtype
        )
        sin_half_tensor = graph_ops.add_constant(
            network, sin_half.shape, sin_half, dtype=work_np_dtype
        )

        rotary_position = position_id
        if media_inputs and prefill_rows:
            from .vision import add_mrope_prompt_rows
            offsets = network.add_input("rotary_position_offsets", trt.int32, (-1, 3))
            profile.set_shape("rotary_position_offsets", (1, 3), (opt_rows, 3), (max_rows, 3))
            if decode_profile is not None:
                decode_profile.set_shape("rotary_position_offsets", (1, 3), (1, 3), (1, 3))
            column = network.add_shuffle(position_id)
            column.reshape_dims = (-1, 1)
            coordinates = network.add_elementwise(
                column.get_output(0), offsets, trt.ElementWiseOperation.SUM).get_output(0)
            text = config.raw.get("text_config", config.raw)
            rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
            cos_half_tensor, sin_half_tensor = add_mrope_prompt_rows(
                network, cos_half_tensor, sin_half_tensor, coordinates,
                rope, rotary_embedding_dim // 2, work_np_dtype,
            )
            # Row i of the per-row tables belongs to row i: positions relative to the first row.
            first = network.add_slice(position_id, (0,), (1,), (1,)).get_output(0)
            rotary_position = network.add_elementwise(
                position_id, first, trt.ElementWiseOperation.SUB).get_output(0)
        elif media_inputs:
            from .vision import add_mrope_rows
            offsets = network.add_input("rotary_position_offsets", trt.int32, (3,))
            coordinates = network.add_elementwise(position_id, offsets, trt.ElementWiseOperation.SUM).get_output(0)
            text = config.raw.get("text_config", config.raw)
            rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
            cos_half_tensor, sin_half_tensor = add_mrope_rows(
                network, cos_half_tensor, sin_half_tensor, coordinates,
                rope, rotary_embedding_dim // 2, work_np_dtype,
            )
            rotary_position = graph_ops.add_constant(network, (1,), np.zeros(1, np.int32), dtype=np.int32)

        # --- Embedding ---
        gather = network.add_gather(embedding_table, token_id, 0)
        hidden_state = gather.get_output(0)
        if media_inputs:
            visual = network.add_input("visual_embedding", work_trt_dtype, (row_dim, hidden))
            selector = network.add_input("use_visual_embedding", trt.int32, (row_dim, 1))
            if prefill_rows:
                profile.set_shape("visual_embedding", (1, hidden), (opt_rows, hidden), (max_rows, hidden))
                profile.set_shape("use_visual_embedding", (1, 1), (opt_rows, 1), (max_rows, 1))
                if decode_profile is not None:
                    decode_profile.set_shape("visual_embedding", (1, hidden), (1, hidden), (1, hidden))
                    decode_profile.set_shape("use_visual_embedding", (1, 1), (1, 1), (1, 1))
            use_visual = network.add_cast(selector, trt.bool).get_output(0)
            hidden_state = network.add_select(use_visual, visual, hidden_state).get_output(0)
        if profile is not None:
            trt_config.add_optimization_profile(profile)
        if decode_profile is not None:
            trt_config.add_optimization_profile(decode_profile)
        hidden_state = broadcast_from_rank0(network, hidden_state, weights)

        if debug_layer_outputs:
            _mark_debug_output(network, hidden_state, "debug_embed")

        # --- Layer stack ---
        present_conv_outputs = []
        present_ssm_outputs = []
        present_k_outputs = []
        present_v_outputs = []
        mamba_counter = 0
        attn_counter = 0

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            lt = layer_types[layer_idx]
            layer_is_fp32 = precision == "fp16" and layer_idx in requested_fp32_layers
            layer_np_dtype = np.float32 if layer_is_fp32 else work_np_dtype
            layer_trt_dtype = trt.float32 if layer_is_fp32 else work_trt_dtype

            def layer_cast(tensor):
                if tensor.dtype == layer_trt_dtype:
                    return tensor
                return network.add_cast(tensor, layer_trt_dtype).get_output(0)

            if lt == "deltanet":
                result = _add_deltanet_layer(
                    network=network,
                    hidden=layer_cast(hidden_state),
                    conv_state_in=layer_cast(conv_state_inputs[mamba_counter]),
                    # Transformers casts the DeltaNet recurrence and its
                    # persistent state to FP32 even for FP16 checkpoints.
                    ssm_state_in=ssm_state_inputs[mamba_counter],
                    eps_tensor=layer_cast(eps_tensor),
                    weights=weights,
                    prefix=prefix,
                    hidden_size=hidden,
                    d_inner=d_inner,
                    d_conv=d_conv,
                    conv_dim=conv_dim,
                    num_heads=deltanet_num_heads,
                    num_kv_heads=deltanet_num_kv_heads,
                    head_dim=deltanet_head_dim,
                    mlp_size=mlp_size,
                    dtype=layer_np_dtype,
                    quant_ctx=quant_ctx,
                    sequence_length=rows,
                    dynamic_gdn=dynamic_gdn,
                    max_gdn_tokens=max_rows,
                )
                hidden_state = result["hidden"]
                present_conv_outputs.append(result["present_conv"])
                present_ssm_outputs.append(result["present_ssm"])
                mamba_counter += 1

            elif lt == "attention":
                result = _add_full_attention_layer(
                    network=network,
                    hidden=layer_cast(hidden_state),
                    cache_k=(cache_k_inputs[attn_counter] if (cache_trt_dtype == trt.fp8 or native_kv) else
                             layer_cast(cache_k_inputs[attn_counter])),
                    cache_v=(cache_v_inputs[attn_counter] if (cache_trt_dtype == trt.fp8 or native_kv) else
                             layer_cast(cache_v_inputs[attn_counter])),
                    attention_mask=None if native_kv else layer_cast(attention_mask),
                    cache_write_idx=cache_write_idx,
                    kv_len=kv_len,
                    position_id=rotary_position,
                    media_attention=media_inputs,
                    cos_half_tensor=layer_cast(cos_half_tensor),
                    sin_half_tensor=layer_cast(sin_half_tensor),
                    eps_tensor=layer_cast(eps_tensor),
                    weights=weights,
                    prefix=prefix,
                    hidden_size=hidden,
                    attn_size=attn_size,
                    kv_attention_size=kv_attention_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    rotary_embedding_dim=rotary_embedding_dim,
                    max_cache_length=max_cache_length,
                    mlp_size=mlp_size,
                    dtype=layer_np_dtype,
                    quant_ctx=quant_ctx,
                    sequence_length=rows,
                )
                hidden_state = result["hidden"]
                present_k_outputs.append(result["present_k"])
                present_v_outputs.append(result["present_v"])
                attn_counter += 1

            if debug_layer_outputs:
                _mark_debug_output(network, hidden_state, f"debug_hidden_{layer_idx}")
            if layer_idx in feature_layers:
                # The pinned DFlash target captures post-decoder residuals,
                # before the final RMSNorm, in the companion's declared order.
                draft_features[layer_idx] = hidden_state

        if feature_layers:
            features = [draft_features[i] for i in feature_layers]
            features = [x if x.dtype == trt.float16 else
                        network.add_cast(x, trt.float16).get_output(0) for x in features]
            combined = network.add_concatenation(features)
            combined.axis = 1
            target_features = combined.get_output(0)
            target_features.name = "target_hidden"
            network.mark_output(target_features)

        if prefill_rows:
            # Only the last row can affect the next token.
            last = network.add_elementwise(
                deltanet_rows.row_count(network, hidden_state),
                graph_ops.add_constant(network, (1,), np.array([1], dtype=np.int64), dtype=np.int64),
                trt.ElementWiseOperation.SUB,
            ).get_output(0)
            hidden_state = deltanet_rows.dynamic_slice(
                network, hidden_state, (last, 0), (1, hidden)
            )

        # --- Final norm ---
        if hidden_state.dtype != work_trt_dtype:
            hidden_state = network.add_cast(hidden_state, work_trt_dtype).get_output(0)
        final_norm = weights.get("final_norm")
        if final_norm is not None and len(final_norm) > 0:
            hidden_state = graph_ops.add_rms_norm(
                network, hidden_state, hidden, final_norm, eps_tensor, dtype=work_np_dtype
            )

        if export_hidden_state:
            target_hidden = hidden_state
            if target_hidden.dtype != trt.float32:
                target_hidden = network.add_cast(target_hidden, trt.float32).get_output(0)
            target_hidden.name = "hidden_state"
            network.mark_output(target_hidden)

        # --- LM head ---
        logits = graph_ops.add_matmul_rhs_constant(
            network, hidden_state, hidden, vocab, weights["w_lm_head"], dtype=work_np_dtype
        )
        b_out = np.zeros(vocab, dtype=work_np_dtype)
        logits = graph_ops.add_bias_sum(network, logits, vocab, b_out, dtype=work_np_dtype)
        logits = broadcast_from_rank0(network, logits, weights)
        if logits.dtype != trt.float32:
            logits = network.add_cast(logits, trt.float32).get_output(0)
        logits.name = "logits"
        network.mark_output(logits)

        # --- Present state outputs ---
        for mi in range(num_mamba):
            pc = present_conv_outputs[mi]
            ps = present_ssm_outputs[mi]
            if pc.dtype != trt.float32:
                pc = network.add_cast(pc, trt.float32).get_output(0)
            if ps.dtype != trt.float32:
                ps = network.add_cast(ps, trt.float32).get_output(0)
            pc.name = graph_ops.layer_tensor_name("present_conv", mi)
            ps.name = graph_ops.layer_tensor_name("present_ssm", mi)
            network.mark_output(pc)
            network.mark_output(ps)

        for ai in range(num_attn):
            pk = present_k_outputs[ai]
            pv = present_v_outputs[ai]
            if native_kv:
                pk.name = graph_ops.layer_tensor_name("cache_k_out", ai)
                pv.name = graph_ops.layer_tensor_name("cache_v_out", ai)
            else:
                if pk.dtype != cache_trt_dtype:
                    pk = network.add_cast(pk, cache_trt_dtype).get_output(0)
                if pv.dtype != cache_trt_dtype:
                    pv = network.add_cast(pv, cache_trt_dtype).get_output(0)
                pk.name = graph_ops.layer_tensor_name("present_k", ai)
                pv.name = graph_ops.layer_tensor_name("present_v", ai)
            network.mark_output(pk)
            network.mark_output(pv)

        # --- Build ---
        if verbose:
            print(
                f"[trtmc build] Building Qwen3.5 hybrid TRT engine "
                f"({num_layers} layers: {num_mamba} deltanet + "
                f"{num_attn} attention, "
                f"hidden={hidden}, d_inner={d_inner}, "
                f"nheads_dn={deltanet_num_heads}, "
                f"head_dim_dn={deltanet_head_dim}, "
                f"cache={max_cache_length}) ...",
                file=sys.stderr,
            )

        plan = builder.build_serialized_network(network, trt_config)
        if plan is None:
            raise RuntimeError("TensorRT engine build failed")

        return memoryview(plan)

    def _load_mtp_weights(self, readers, weights, config):
        """Load the actual embedded head without unpacking prepared projections."""
        text = config.raw.get("text_config", config.raw)
        if text.get("mtp_num_hidden_layers") != 1 or not _has_tensor(readers, "mtp.fc.weight"):
            raise ValueError("Qwen3.5 MTP requires one embedded trained draft layer")
        prefix = "mtp_layer"
        weights[f"{prefix}.fc"] = load_projection(readers, "mtp.fc")
        for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden"):
            weights[f"{prefix}.{name}"] = 1.0 + _load_tensor(readers, f"mtp.{name}.weight").astype(np.float32)
        for source, target in (("input_layernorm", "input_norm"), ("post_attention_layernorm", "post_attn_norm")):
            weights[f"{prefix}.{target}"] = 1.0 + _load_tensor(readers, f"mtp.layers.0.{source}.weight").astype(np.float32)
        for norm in ("q_norm", "k_norm"):
            if not _has_tensor(readers, f"mtp.layers.0.self_attn.{norm}.weight"):
                raise KeyError(f"Missing required MTP norm: {norm}")
        self._load_attention_weights(
            readers, weights, prefix, "mtp.layers.0", config.hidden_size,
            weights["_attn_size"], config.num_key_value_heads * config.head_dim,
            config.num_attention_heads, config.num_key_value_heads, config.head_dim,
        )
        self._load_mlp_weights(readers, weights, prefix, "mtp.layers.0", config.hidden_size, config.intermediate_size)
        weights["mtp_final_norm"] = 1.0 + _load_tensor(readers, "mtp.norm.weight").astype(np.float32)

    def build_mtp_engine(
        self, config: ModelConfig, weights: WeightDict,
        max_cache_length: int, *, precision: str = "fp32",
        verbose: bool = False, media_inputs: bool = False,
    ) -> memoryview:
        """Build the MTP (multi-token-prediction) draft-head TRT engine.

        Follows the pinned Qwen3.5 embedded-draft forward pass:
            embeds = pre_fc_norm_embedding(embed_tokens(next_token_id))
            hs     = pre_fc_norm_hidden(hidden_state)   # main engine's final hidden state at pos n
            fused  = fc(cat([embeds, hs], dim=-1))      # embeds first, hidden second
            fused  = one ordinary decoder layer (mtp.layers.0) -- real
                     self-attention with its OWN KV cache, not stateless
            logits = lm_head(norm(fused))                # draft token n+2

        Shared LM-head and prepared draft projections retain source packing and
        calibrated scales through the owning PreparedLinear representation.

        Caller contract: `next_token_id` is the token the main engine just
        produced at position n (i.e. token n+1); `position_id` must be the
        position that token would use on a normal decode step (n+1);
        `mtp_cache_k`/`mtp_cache_v` are this engine's OWN persistent cache,
        separate from the main engine's per-layer caches, fed back from
        `mtp_present_k`/`mtp_present_v` every step (not skippable -- MTP's
        attention history desyncs from the main model's token stream
        otherwise).
        """
        if "mtp_layer.fc" not in weights:
            raise ValueError(
                "weights has no MTP head -- checkpoint does not ship mtp.* tensors")

        hidden = config.hidden_size
        vocab = config.vocab_size
        attn_size: int = weights["_attn_size"]
        mlp_size: int = weights["_mlp_size"]
        partial_rotary_factor: float = weights["_partial_rotary_factor"]
        rope_theta: float = weights["_rope_theta"]

        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = attn_size // num_heads
        kv_attention_size = num_kv_heads * head_dim
        rotary_embedding_dim = int(head_dim * partial_rotary_factor)
        attention_window = max_cache_length + 1

        if precision == "fp16":
            work_np_dtype, work_trt_dtype = np.float16, trt.float16
        elif precision == "fp32":
            work_np_dtype, work_trt_dtype = np.float32, trt.float32
        else:
            raise ValueError(
                f"Unsupported Qwen3.5 precision {precision!r}; expected fp32 or fp16")

        cache_trt_dtype = trt.fp8 if weights.get("_fp8_kv_cache", False) else work_trt_dtype

        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        trt_config = builder.create_builder_config()
        trt_config.builder_optimization_level = 1
        trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

        # --- Inputs ---
        next_token_id = network.add_input("next_token_id", trt.int32, (1,))
        position_id = network.add_input("position_id", trt.int32, (1,))
        hidden_state_in = network.add_input(
            "hidden_state", trt.float32, (1, hidden))
        attention_mask = network.add_input(
            "attention_mask", trt.float32, (1, attention_window))
        cache_k = network.add_input(
            "mtp_cache_k", cache_trt_dtype, (max_cache_length, kv_attention_size))
        cache_v = network.add_input(
            "mtp_cache_v", cache_trt_dtype, (max_cache_length, kv_attention_size))

        if work_trt_dtype != trt.float32:
            attention_mask = network.add_cast(
                attention_mask, work_trt_dtype).get_output(0)
            hidden_state_in = network.add_cast(
                hidden_state_in, work_trt_dtype).get_output(0)

        # --- Shared constants ---
        embedding_table = graph_ops.add_constant(
            network, (vocab, hidden), weights["embedding"], dtype=work_np_dtype)
        eps_tensor = graph_ops.add_constant(
            network, (1, 1),
            np.array([config.rms_norm_eps], dtype=work_np_dtype),
            dtype=work_np_dtype)
        cos_half = graph_ops.make_rope_table_half_dim(
            attention_window, head_dim, rope_theta,
            cosine=True, partial_rotary_factor=partial_rotary_factor)
        sin_half = graph_ops.make_rope_table_half_dim(
            attention_window, head_dim, rope_theta,
            cosine=False, partial_rotary_factor=partial_rotary_factor)
        cos_half_tensor = graph_ops.add_constant(
            network, cos_half.shape, cos_half, dtype=work_np_dtype)
        sin_half_tensor = graph_ops.add_constant(
            network, sin_half.shape, sin_half, dtype=work_np_dtype)

        rotary_position = position_id
        if media_inputs:
            from .vision import add_mrope_rows
            offsets = network.add_input("rotary_position_offsets", trt.int32, (3,))
            coordinates = network.add_elementwise(
                position_id, offsets, trt.ElementWiseOperation.SUM).get_output(0)
            text = config.raw.get("text_config", config.raw)
            rope = text.get("rope_parameters") or text.get("rope_scaling") or {}
            cos_half_tensor, sin_half_tensor = add_mrope_rows(
                network, cos_half_tensor, sin_half_tensor, coordinates,
                rope, rotary_embedding_dim // 2, work_np_dtype,
            )
            rotary_position = graph_ops.add_constant(
                network, (1,), np.zeros(1, np.int32), dtype=np.int32)

        # --- inputs_embeds = pre_fc_norm_embedding(embed_tokens(next_token_id)) ---
        gather = network.add_gather(embedding_table, next_token_id, 0)
        gather_out = gather.get_output(0)
        if work_trt_dtype != trt.float32:
            # Match the hidden input working dtype before norm and fusion.
            gather_out = network.add_cast(gather_out, work_trt_dtype).get_output(0)
        if media_inputs:
            # Teacher-forced media prefill consumes the same visual row as the
            # target, before the draft's embedding norm/fusion with prior hidden.
            visual = network.add_input("visual_embedding", work_trt_dtype, (1, hidden))
            selector = network.add_input("use_visual_embedding", trt.int32, (1, 1))
            use_visual = network.add_cast(selector, trt.bool).get_output(0)
            gather_out = network.add_select(use_visual, visual, gather_out).get_output(0)
        inputs_embeds = graph_blocks.apply_norm(
            network, gather_out, hidden,
            weights["mtp_layer.pre_fc_norm_embedding"], None,
            eps_tensor, "rmsnorm", dtype=work_np_dtype)

        # --- hidden_states = pre_fc_norm_hidden(hidden_state) ---
        hs = graph_blocks.apply_norm(
            network, hidden_state_in, hidden,
            weights["mtp_layer.pre_fc_norm_hidden"], None,
            eps_tensor, "rmsnorm", dtype=work_np_dtype)

        # --- fused = fc(cat([inputs_embeds, hidden_states])) ---
        fused_cat = network.add_concatenation([inputs_embeds, hs])
        fused_cat.axis = 1
        matmul = _projection_matmul(network, work_np_dtype)
        fused = matmul(
            fused_cat.get_output(0), 2 * hidden, hidden,
            weights.get("mtp_layer.fc"), "mtp_layer.fc")

        # --- one ordinary decoder layer: real self-attention + its own KV cache ---
        # Match target attention/rotary dtypes, preserving packed FP8 cache.
        def _layer_cast(tensor):
            if tensor.dtype in (work_trt_dtype, trt.fp8):
                return tensor
            return network.add_cast(tensor, work_trt_dtype).get_output(0)

        result = _add_full_attention_layer(
            network=network,
            hidden=_layer_cast(fused),
            cache_k=_layer_cast(cache_k),
            cache_v=_layer_cast(cache_v),
            attention_mask=_layer_cast(attention_mask),
            position_id=rotary_position,
            media_attention=media_inputs,
            cos_half_tensor=_layer_cast(cos_half_tensor),
            sin_half_tensor=_layer_cast(sin_half_tensor),
            eps_tensor=_layer_cast(eps_tensor),
            weights=weights,
            prefix="mtp_layer",
            hidden_size=hidden,
            attn_size=attn_size,
            kv_attention_size=kv_attention_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rotary_embedding_dim=rotary_embedding_dim,
            max_cache_length=max_cache_length,
            mlp_size=mlp_size,
            dtype=work_np_dtype,
        )
        mtp_hidden = result["hidden"]
        present_k = result["present_k"]
        present_v = result["present_v"]

        # --- norm -> lm_head ---
        if mtp_hidden.dtype != work_trt_dtype:
            mtp_hidden = network.add_cast(mtp_hidden, work_trt_dtype).get_output(0)
        mtp_hidden = graph_ops.add_rms_norm(
            network, mtp_hidden, hidden, weights["mtp_final_norm"], eps_tensor,
            dtype=work_np_dtype)

        # The pinned source returns POST-final-norm hidden states for the
        # next self-chained draft. Reusing the pre-norm residual changes the
        # trained proposal computation, even when target verification masks it.
        draft_hidden = mtp_hidden
        if draft_hidden.dtype != trt.float32:
            draft_hidden = network.add_cast(draft_hidden, trt.float32).get_output(0)
        draft_hidden.name = "mtp_hidden_state"
        network.mark_output(draft_hidden)

        lm_head_matmul = _projection_matmul(network, work_np_dtype)
        mtp_logits = lm_head_matmul(
            mtp_hidden, hidden, vocab, weights.get("w_lm_head"), "w_lm_head")
        if mtp_logits.dtype != trt.float32:
            mtp_logits = network.add_cast(mtp_logits, trt.float32).get_output(0)
        mtp_logits.name = "mtp_logits"
        network.mark_output(mtp_logits)

        if present_k.dtype != cache_trt_dtype:
            present_k = network.add_cast(present_k, cache_trt_dtype).get_output(0)
        if present_v.dtype != cache_trt_dtype:
            present_v = network.add_cast(present_v, cache_trt_dtype).get_output(0)
        present_k.name = "mtp_present_k"
        present_v.name = "mtp_present_v"
        network.mark_output(present_k)
        network.mark_output(present_v)

        if verbose:
            print(f"[trtmc build] Building Qwen3.5 MTP draft-head TRT engine "
                  f"(hidden={hidden}, attn_size={attn_size}, mlp={mlp_size}) ...",
                  file=sys.stderr)

        plan = builder.build_serialized_network(network, trt_config)
        if plan is None:
            raise RuntimeError("TensorRT MTP engine build failed")

        return memoryview(plan)


    def build_engine_multi_token(
        self, config: ModelConfig, weights: WeightDict,
        max_cache_length: int, seq_len: int, *, precision: str = "fp32",
        verbose: bool = False, media_inputs: bool = False,
    ) -> memoryview:
        """Build a TRT engine that processes `seq_len` NEW tokens in one call,
        emitting `seq_len` rows of logits -- one prediction per position.

        Exists to let MTP's draft token(s) be verified against what the main
        model actually predicts, in one engine call instead of `seq_len`
        separate ones. This preserves the requested multi-position verifier;
        no performance claim is implied.

        Implementation: NOT a rewrite of the per-layer graph code. This
        chains `seq_len` ordinary single-token sub-steps together inside one
        TensorRT network, reusing `_add_deltanet_layer`/
        `_add_full_attention_layer` verbatim per sub-step -- the same
        composition every existing multi-step *driver loop* in this family
        already does across separate engine calls, just fused into one
        `build_serialized_network()` call so it runs as a single kernel
        launch sequence with no host round-trip between sub-steps.

        DeltaNet layers need no change at all: their recurrence
        (`conv_state`/`ssm_state`) is already expressed as "one call = one
        step", so chaining `result["present_conv"/"present_ssm"]` from
        sub-step t into sub-step t+1's `conv_state_in`/`ssm_state_in` is
        exactly what the existing function already supports.

        Full-attention layers also need no change to `_add_full_attention_layer`
        itself: sub-step t is called with `max_cache_length=max_cache_length+t`
        (so its internal `attention_window = max_cache_length+t+1` grows by
        one each sub-step) and a `cache_k`/`cache_v` tensor of matching
        width, built by concatenating the previous sub-step's cache with
        this sub-step's own new K/V row. Since every value here (`seq_len`,
        `t`, `max_cache_length`) is a Python-level constant at graph-build
        time, these growing shapes are ordinary static TRT shapes, not
        dynamic ones.

        Attention-mask contract: `attention_mask` input covers only the
        *persistent* cache (`max_cache_length` columns, same convention as
        `build_engine`'s single-token mask). No external input is needed for
        the `seq_len` new tokens' mutual causal visibility -- sub-step t's
        attention only ever reads a cache tensor of width
        `max_cache_length+t+1` (this sub-step's own row plus everything
        already grown), so any "future" new-token column is structurally
        unreachable, not merely masked. Each sub-step appends `t+1` zero
        (unmasked) columns onto the external mask itself for this reason.

        Outputs:
          - `logits`: shape `(seq_len, vocab)`, one row per sub-step.
          - `hidden_states`: shape `(seq_len, hidden_size)`, the final-normed
            hidden state behind each `logits` row -- reusable to derive the
            next MTP draft without another main-engine call.
          - `present_conv_{i}`/`present_ssm_{i}`: FINAL state after all
            `seq_len` sub-steps (DeltaNet layers). CAUTION: only valid to
            commit as the new persistent state if every sub-step's token was
            real/accepted -- if a later sub-step's token turns out to be a
            rejected draft, this reflects the wrong recurrence and must be
            discarded (re-run the single-token engine on the accepted
            prefix instead).
          - `present_k_{i}`/`present_v_{i}`: shape `(seq_len, kv_attention_size)`
            -- one new K/V row per sub-step, for the caller to write back
            into the persistent cache at consecutive positions.
        """
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers

        layer_types: list[str] = weights["_layer_types"]
        d_inner: int = weights["_d_inner"]
        d_conv: int = weights["_d_conv"]
        conv_dim: int = weights["_conv_dim"]
        deltanet_num_heads: int = weights["_deltanet_num_heads"]
        deltanet_num_kv_heads: int = weights["_deltanet_num_kv_heads"]
        deltanet_head_dim: int = weights["_deltanet_head_dim"]
        num_mamba: int = weights["_num_mamba_layers"]
        num_attn: int = weights["_num_attention_layers"]
        attn_size: int = weights["_attn_size"]
        mlp_size: int = weights["_mlp_size"]
        partial_rotary_factor: float = weights["_partial_rotary_factor"]
        rope_theta: float = weights["_rope_theta"]

        if precision == "fp16":
            work_np_dtype, work_trt_dtype = np.float16, trt.float16
        elif precision == "fp32":
            work_np_dtype, work_trt_dtype = np.float32, trt.float32
        else:
            raise ValueError(
                f"Unsupported Qwen3.5 precision {precision!r}; expected fp32 or fp16")

        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = attn_size // num_heads
        kv_attention_size = num_kv_heads * head_dim
        rotary_embedding_dim = int(head_dim * partial_rotary_factor)

        cache_trt_dtype = trt.fp8 if weights.get("_fp8_kv_cache", False) else work_trt_dtype

        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        trt_config = builder.create_builder_config()
        trt_config.builder_optimization_level = 1
        trt_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

        # --- Inputs ---
        token_ids = network.add_input("token_ids", trt.int32, (seq_len,))
        position_ids = network.add_input("position_ids", trt.int32, (seq_len,))
        attention_mask = network.add_input(
            "attention_mask", trt.float32, (1, max_cache_length))

        conv_state_inputs = []
        ssm_state_inputs = []
        for mi in range(num_mamba):
            cs = network.add_input(
                graph_ops.layer_tensor_name("conv_state", mi),
                trt.float32, (conv_dim, d_conv))
            ss = network.add_input(
                graph_ops.layer_tensor_name("ssm_state", mi),
                trt.float32, (deltanet_num_heads, deltanet_head_dim, deltanet_head_dim))
            conv_state_inputs.append(cs)
            ssm_state_inputs.append(ss)

        cache_k_inputs = []
        cache_v_inputs = []
        for ai in range(num_attn):
            ck = network.add_input(
                graph_ops.layer_tensor_name("cache_k", ai),
                cache_trt_dtype, (max_cache_length, kv_attention_size))
            cv = network.add_input(
                graph_ops.layer_tensor_name("cache_v", ai),
                cache_trt_dtype, (max_cache_length, kv_attention_size))
            cache_k_inputs.append(ck)
            cache_v_inputs.append(cv)

        (
            attention_mask,
            conv_state_inputs,
            ssm_state_inputs,
            cache_k_inputs,
            cache_v_inputs,
        ) = _prepare_runtime_inputs(
            network, work_trt_dtype, attention_mask,
            conv_state_inputs, ssm_state_inputs,
            cache_k_inputs, cache_v_inputs,
        )

        # --- Shared constants ---
        embedding_table = graph_ops.add_constant(
            network, (vocab, hidden), weights["embedding"], dtype=work_np_dtype)
        eps_tensor = graph_ops.add_constant(
            network, (1, 1),
            np.array([config.rms_norm_eps], dtype=work_np_dtype),
            dtype=work_np_dtype)

        # Sized for the worst case: the last sub-step's furthest position.
        table_len = max_cache_length + seq_len
        cos_half = graph_ops.make_rope_table_half_dim(
            table_len, head_dim, rope_theta,
            cosine=True, partial_rotary_factor=partial_rotary_factor)
        sin_half = graph_ops.make_rope_table_half_dim(
            table_len, head_dim, rope_theta,
            cosine=False, partial_rotary_factor=partial_rotary_factor)
        cos_half_tensor = graph_ops.add_constant(
            network, cos_half.shape, cos_half, dtype=work_np_dtype)
        sin_half_tensor = graph_ops.add_constant(
            network, sin_half.shape, sin_half, dtype=work_np_dtype)

        # Attention and rotary inputs use the requested working dtype.
        if work_trt_dtype != trt.float32:
            eps_tensor = network.add_cast(eps_tensor, work_trt_dtype).get_output(0)
            cos_half_tensor = network.add_cast(cos_half_tensor, work_trt_dtype).get_output(0)
            sin_half_tensor = network.add_cast(sin_half_tensor, work_trt_dtype).get_output(0)

        # Verification runs only generated text after media prefill. Cache
        # positions remain physical; every substep shares the logical RoPE delta.
        rotary_offsets = None
        if media_inputs:
            rotary_offsets = network.add_input("rotary_position_offsets", trt.int32, (3,))

        # --- Embed all seq_len tokens up front ---
        gather = network.add_gather(embedding_table, token_ids, 0)
        embeds = gather.get_output(0)  # (seq_len, hidden)
        if work_trt_dtype != trt.float32:
            embeds = network.add_cast(embeds, work_trt_dtype).get_output(0)

        running_conv = list(conv_state_inputs)
        running_ssm = list(ssm_state_inputs)
        running_cache_k = list(cache_k_inputs)
        running_cache_v = list(cache_v_inputs)
        per_step_logits = []
        per_step_hidden = []
        per_layer_new_k = [[] for _ in range(num_attn)]
        per_layer_new_v = [[] for _ in range(num_attn)]

        for t in range(seq_len):
            hidden_slice = network.add_slice(
                embeds, start=(t, 0), shape=(1, hidden), stride=(1, 1))
            hidden_state = hidden_slice.get_output(0)
            pos_slice = network.add_slice(
                position_ids, start=(t,), shape=(1,), stride=(1,))
            position_id_t = pos_slice.get_output(0)
            rotary_position_t = position_id_t
            cos_t, sin_t = cos_half_tensor, sin_half_tensor
            if media_inputs:
                # All generated-text axes have the same logical position. The
                # scheduler replicates the decode delta across the three axes,
                # so ordinary RoPE at physical+delta is exactly the MRoPE row.
                # Preserve the ordinary table graph instead of composing a
                # separate three-axis gather/concatenation at every substep.
                delta = network.add_slice(
                    rotary_offsets, start=(0,), shape=(1,), stride=(1,)).get_output(0)
                rotary_position_t = network.add_elementwise(
                    position_id_t, delta, trt.ElementWiseOperation.SUM).get_output(0)

            # This sub-step's own t+1 new-token columns are always causally
            # valid (unmasked) -- see docstring above.
            zeros_t = graph_ops.add_constant(
                network, (1, t + 1),
                np.zeros((1, t + 1), dtype=work_np_dtype), dtype=work_np_dtype)
            if zeros_t.dtype != attention_mask.dtype:
                zeros_t = network.add_cast(zeros_t, attention_mask.dtype).get_output(0)
            mask_concat = network.add_concatenation([attention_mask, zeros_t])
            mask_concat.axis = 1
            mask_t = mask_concat.get_output(0)

            mamba_counter = 0
            attn_counter = 0
            for layer_idx in range(num_layers):
                prefix = f"layer.{layer_idx}"
                lt = layer_types[layer_idx]

                if lt == "deltanet":
                    result = _add_deltanet_layer(
                        network=network,
                        hidden=hidden_state,
                        conv_state_in=running_conv[mamba_counter],
                        ssm_state_in=running_ssm[mamba_counter],
                        eps_tensor=eps_tensor,
                        weights=weights,
                        prefix=prefix,
                        hidden_size=hidden,
                        d_inner=d_inner,
                        d_conv=d_conv,
                        conv_dim=conv_dim,
                        num_heads=deltanet_num_heads,
                        num_kv_heads=deltanet_num_kv_heads,
                        head_dim=deltanet_head_dim,
                        mlp_size=mlp_size,
                        dtype=work_np_dtype,
                                )
                    hidden_state = result["hidden"]
                    running_conv[mamba_counter] = result["present_conv"]
                    running_ssm[mamba_counter] = result["present_ssm"]
                    mamba_counter += 1

                elif lt == "attention":
                    result = _add_full_attention_layer(
                        network=network,
                        hidden=hidden_state,
                        cache_k=running_cache_k[attn_counter],
                        cache_v=running_cache_v[attn_counter],
                        attention_mask=mask_t,
                        position_id=rotary_position_t,
                        cos_half_tensor=cos_t,
                        sin_half_tensor=sin_t,
                        media_attention=media_inputs,
                        eps_tensor=eps_tensor,
                        weights=weights,
                        prefix=prefix,
                        hidden_size=hidden,
                        attn_size=attn_size,
                        kv_attention_size=kv_attention_size,
                        num_heads=num_heads,
                        num_kv_heads=num_kv_heads,
                        head_dim=head_dim,
                        rotary_embedding_dim=rotary_embedding_dim,
                        max_cache_length=max_cache_length + t,
                        mlp_size=mlp_size,
                        dtype=work_np_dtype,
                                )
                    hidden_state = result["hidden"]
                    new_k = result["present_k"]
                    new_v = result["present_v"]
                    per_layer_new_k[attn_counter].append(new_k)
                    per_layer_new_v[attn_counter].append(new_v)

                    grow_k = network.add_concatenation(
                        [running_cache_k[attn_counter], new_k])
                    grow_k.axis = 0
                    grow_v = network.add_concatenation(
                        [running_cache_v[attn_counter], new_v])
                    grow_v.axis = 0
                    running_cache_k[attn_counter] = grow_k.get_output(0)
                    running_cache_v[attn_counter] = grow_v.get_output(0)
                    attn_counter += 1

            # --- Final norm + lm_head for this sub-step ---
            hs = hidden_state
            if hs.dtype != work_trt_dtype:
                hs = network.add_cast(hs, work_trt_dtype).get_output(0)
            final_norm = weights.get("final_norm")
            if final_norm is not None and len(final_norm) > 0:
                hs = graph_ops.add_rms_norm(
                    network, hs, hidden, final_norm, eps_tensor,
                    dtype=work_np_dtype)
            hs_out = hs
            if hs_out.dtype != trt.float32:
                hs_out = network.add_cast(hs_out, trt.float32).get_output(0)
            per_step_hidden.append(hs_out)

            lm_head_matmul = _projection_matmul(network, work_np_dtype)
            logits_t = lm_head_matmul(
                hs, hidden, vocab, weights.get("w_lm_head"), "w_lm_head")
            b_out = np.zeros(vocab, dtype=work_np_dtype)
            logits_t = graph_ops.add_bias_sum(
                network, logits_t, vocab, b_out, dtype=work_np_dtype)
            if logits_t.dtype != trt.float32:
                logits_t = network.add_cast(logits_t, trt.float32).get_output(0)
            per_step_logits.append(logits_t)

        # --- Outputs ---
        logits_cat = network.add_concatenation(per_step_logits)
        logits_cat.axis = 0
        logits_out = logits_cat.get_output(0)
        logits_out.name = "logits"
        network.mark_output(logits_out)

        # hidden_states[t] = final-normed hidden state used to produce
        # logits[t] -- lets a caller re-derive the NEXT MTP draft from any
        # sub-step's result without an extra main-engine call (e.g. after
        # accept, bootstrap the following round from hidden_states[-1]; on
        # reject, hidden_states[0] is still valid since sub-step 0's token
        # was real regardless of what happened at later sub-steps).
        hidden_states_cat = network.add_concatenation(per_step_hidden)
        hidden_states_cat.axis = 0
        hidden_states_out = hidden_states_cat.get_output(0)
        hidden_states_out.name = "hidden_states"
        network.mark_output(hidden_states_out)

        for mi in range(num_mamba):
            pc = running_conv[mi]
            ps = running_ssm[mi]
            if pc.dtype != trt.float32:
                pc = network.add_cast(pc, trt.float32).get_output(0)
            if ps.dtype != trt.float32:
                ps = network.add_cast(ps, trt.float32).get_output(0)
            pc.name = graph_ops.layer_tensor_name("present_conv", mi)
            ps.name = graph_ops.layer_tensor_name("present_ssm", mi)
            network.mark_output(pc)
            network.mark_output(ps)

        for ai in range(num_attn):
            stacked_k = network.add_concatenation(per_layer_new_k[ai])
            stacked_k.axis = 0
            stacked_v = network.add_concatenation(per_layer_new_v[ai])
            stacked_v.axis = 0
            pk = stacked_k.get_output(0)
            pv = stacked_v.get_output(0)
            if pk.dtype != cache_trt_dtype:
                pk = network.add_cast(pk, cache_trt_dtype).get_output(0)
            if pv.dtype != cache_trt_dtype:
                pv = network.add_cast(pv, cache_trt_dtype).get_output(0)
            pk.name = graph_ops.layer_tensor_name("present_k", ai)
            pv.name = graph_ops.layer_tensor_name("present_v", ai)
            network.mark_output(pk)
            network.mark_output(pv)

        if verbose:
            print(f"[trtmc build] Building Qwen3.5 multi-token ({seq_len}-token) "
                  f"TRT engine (hidden={hidden}, cache={max_cache_length}) ...",
                  file=sys.stderr)

        plan = builder.build_serialized_network(network, trt_config)
        if plan is None:
            raise RuntimeError("TensorRT multi-token engine build failed")

        return memoryview(plan)


    def get_bundle_config_overrides(self, config: ModelConfig) -> dict:
        """Inject hybrid-specific config fields into the bundle."""
        raw = config.raw
        text_cfg = raw.get("text_config", raw)

        raw_layer_types = text_cfg.get("layer_types", [])
        layer_types = _parse_layer_types(raw_layer_types)

        deltanet_num_heads = text_cfg.get("linear_num_value_heads", 32)
        deltanet_head_dim = text_cfg.get(
            "linear_value_head_dim", text_cfg.get("linear_key_head_dim", 128)
        )
        deltanet_num_kv_heads = text_cfg.get("linear_num_key_heads", 16)
        d_inner = deltanet_num_heads * deltanet_head_dim
        d_conv = text_cfg.get("linear_conv_kernel_dim", 4)
        deltanet_qk_dim = deltanet_num_kv_heads * deltanet_head_dim
        conv_dim = deltanet_qk_dim + deltanet_qk_dim + d_inner

        num_mamba = sum(1 for lt in layer_types if lt == "deltanet")
        num_attn = sum(1 for lt in layer_types if lt == "attention")

        return {
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
            "bos_token_id": config.bos_token_id,
            "eos_token_id": config.eos_token_id,
            "layer_types": layer_types,
            "num_mamba_layers": num_mamba,
            "num_attention_layers": num_attn,
            "d_inner": d_inner,
            "mamba_d_state": deltanet_head_dim,
            "mamba_d_conv": d_conv,
            "mamba_nheads": deltanet_num_heads,
            "mamba_head_dim": deltanet_head_dim,
            "conv_dim": conv_dim,
        }


def _mark_debug_output(
    network: trt.INetworkDefinition,
    tensor: trt.ITensor,
    name: str,
) -> None:
    identity = network.add_identity(tensor)
    cast = network.add_cast(identity.get_output(0), trt.float32)
    out = cast.get_output(0)
    out.name = name
    network.mark_output(out)


def _add_deltanet_layer(
    *,
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    conv_state_in: trt.ITensor,
    ssm_state_in: trt.ITensor,
    eps_tensor: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    d_inner: int,
    d_conv: int,
    conv_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    mlp_size: int,
    dtype: np.dtype = np.float32,
    quant_ctx: Qwen35QuantContext | None = None,
    sequence_length: int | None = 1,
    dynamic_gdn: bool = False,
    max_gdn_tokens: int = 1,
) -> dict[str, trt.ITensor]:
    """Add one Gated DeltaNet layer over one row, or ``S`` rows when ``sequence_length`` is None.

    DeltaNet uses delta-rule linear attention with:
      - Conv1d on QKV projection output
      - L2-normalized Q,K with Compact GQA/MQA K/V
      - Per-head decay (A_log + softplus(a + dt_bias))
      - Per-head beta (write strength via sigmoid)
      - Delta rule state update: S' = decay*S + outer(k, (v - S@k)*beta)
      - Gated output: norm(S'@q) * silu(z) * norm_weight

    Returns: {hidden, present_conv, present_ssm}
    """
    # ===== 1. RMSNorm =====
    normed = graph_ops.add_rms_norm(
        network, hidden, hidden_size, weights[f"{prefix}.input_norm"], eps_tensor, dtype=dtype
    )

    # ===== 2. Input projections =====
    # QKV combined: [1, hidden] -> [1, conv_dim]
    qkv = _projection(
        network, normed, hidden_size, conv_dim, weights, f"{prefix}.deltanet_in_proj_qkv", dtype=dtype, quant_ctx=quant_ctx
    )

    # Gate (z): [1, hidden] -> [1, d_inner]
    z = _projection(
        network, normed, hidden_size, d_inner, weights, f"{prefix}.deltanet_z_proj", dtype=dtype, quant_ctx=quant_ctx
    )

    # Decay projection (a): [1, hidden] -> [1, num_heads]
    a_raw = _projection(
        network, normed, hidden_size, num_heads, weights, f"{prefix}.deltanet_a_proj", dtype=dtype, quant_ctx=quant_ctx
    )

    # Beta projection (b): [T, hidden] -> [T, num_heads]
    b_raw = _projection(
        network, normed, hidden_size, num_heads, weights, f"{prefix}.deltanet_b_proj", dtype=dtype, quant_ctx=quant_ctx
    )

    if dynamic_gdn:
        conv_w = graph_ops.add_constant(
            network, (conv_dim, d_conv), weights[f"{prefix}.conv1d_weight"], dtype=dtype
        )
        conv_bias = graph_ops.add_constant(
            network, (conv_dim,), weights[f"{prefix}.conv1d_bias"], dtype=dtype
        )
        a_const = graph_ops.add_constant(
            network, (num_heads,), weights[f"{prefix}.A"], dtype=np.float32
        )
        dt_bias = graph_ops.add_constant(
            network, (num_heads,), weights[f"{prefix}.dt_bias"], dtype=np.float32
        )
        norm_w = graph_ops.add_constant(
            network, (d_inner,), weights[f"{prefix}.deltanet_norm"], dtype=np.float32
        )
        gated_out, present_conv, present_ssm = native_kernels.add_gdn_forward(
            network,
            qkv=qkv,
            z=z,
            a_raw=a_raw,
            b_raw=b_raw,
            conv_state_in=conv_state_in,
            conv_w=conv_w,
            conv_bias=conv_bias,
            A=a_const,
            dt_bias=dt_bias,
            norm_w=norm_w,
            ssm_state_in=ssm_state_in,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_tokens=max_gdn_tokens,
            gate_type="silu",
            eps=1e-6,
        )
    else:
        mixer = _add_deltanet_mixer_rows if sequence_length is None else _add_deltanet_mixer_step
        mixer_output, present_conv, present_ssm = mixer(
            network,
            qkv=qkv,
            a_raw=a_raw,
            b_raw=b_raw,
            conv_state_in=conv_state_in,
            ssm_state_in=ssm_state_in,
            weights=weights,
            prefix=prefix,
            d_inner=d_inner,
            d_conv=d_conv,
            conv_dim=conv_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=dtype,
        )

        # ===== 10. Gated RMSNorm per-head: weight * norm(output) * silu(z) =====
        # The reference recurrent kernel returns the attention output in the model
        # storage dtype before Qwen3_5RMSNormGated casts it back to FP32.
        recurrent_output = mixer_output
        rows = 1 if sequence_length is not None else -1
        head_shape = (num_heads, head_dim) if sequence_length is not None else (-1, num_heads, head_dim)
        if recurrent_output.dtype != hidden.dtype:
            recurrent_output = network.add_cast(recurrent_output, hidden.dtype).get_output(0)

        # HF norm operates per head_v_dim: reshape to [num_heads, head_dim], norm, reshape back
        deltanet_norm_w = weights[f"{prefix}.deltanet_norm"]
        # Use same eps as HF Qwen3_5RMSNormGated (config.rms_norm_eps = 1e-6)
        eps_small = graph_ops.add_constant(
            network, (1, 1), np.array([1e-6], dtype=np.float32), dtype=np.float32
        )

        # Reshape output and z to [num_heads, head_dim] for per-head norm
        output_heads = network.add_shuffle(recurrent_output)
        output_heads.reshape_dims = head_shape
        norm_input = output_heads.get_output(0)
        norm_output_dtype = norm_input.dtype
        if dtype != np.float32:
            norm_input = network.add_cast(norm_input, trt.float32).get_output(0)

        # Per-head RMSNorm: norm each head independently
        sq = network.add_elementwise(norm_input, norm_input, trt.ElementWiseOperation.PROD)
        head_axis = len(head_shape) - 1
        mean = network.add_reduce(
            sq.get_output(0), trt.ReduceOperation.AVG, 1 << head_axis, keep_dims=True
        )
        if head_axis == 2:
            eps_small = network.add_shuffle(eps_small)
            eps_small.reshape_dims = (1, 1, 1)
            eps_small = eps_small.get_output(0)
        denom_in = network.add_elementwise(mean.get_output(0), eps_small, trt.ElementWiseOperation.SUM)
        sqrt_l = network.add_unary(denom_in.get_output(0), trt.UnaryOperation.SQRT)
        recip = network.add_unary(sqrt_l.get_output(0), trt.UnaryOperation.RECIP)
        normalized = network.add_elementwise(
            norm_input, recip.get_output(0), trt.ElementWiseOperation.PROD
        )

        # Reshape back and apply weight
        norm_flat = network.add_shuffle(normalized.get_output(0))
        norm_flat.reshape_dims = (rows, d_inner)
        gamma_t = graph_ops.add_constant(network, (1, d_inner), deltanet_norm_w, dtype=np.float32)
        normed_output = network.add_elementwise(
            norm_flat.get_output(0), gamma_t, trt.ElementWiseOperation.PROD
        )
        normed_output_tensor = normed_output.get_output(0)
        if normed_output_tensor.dtype != norm_output_dtype:
            normed_output_tensor = network.add_cast(normed_output_tensor, norm_output_dtype).get_output(
                0
            )

        # Gate: multiply by silu(z)
        z_activated = graph_ops.add_activation(network, z, "silu", dtype=dtype)
        gated = network.add_elementwise(
            normed_output_tensor, z_activated, trt.ElementWiseOperation.PROD
        )
        gated_out = gated.get_output(0)

    # ===== 11. Output projection + residual =====
    out = _projection(
        network, gated_out, d_inner, hidden_size, weights, f"{prefix}.deltanet_out_proj", dtype=dtype, quant_ctx=quant_ctx
    )

    out = add_all_reduce_sum(network, out, weights)
    residual = network.add_elementwise(hidden, out, trt.ElementWiseOperation.SUM)
    hidden_after_attn = residual.get_output(0)

    # ===== 12. Post-attention norm + SwiGLU MLP + residual =====
    post_normed = graph_ops.add_rms_norm(
        network,
        hidden_after_attn,
        hidden_size,
        weights[f"{prefix}.post_attn_norm"],
        eps_tensor,
        dtype=dtype,
    )

    mlp_out = graph_blocks.add_swiglu_mlp(
        network,
        post_normed,
        weights=weights,
        prefix=prefix,
        hidden_size=hidden_size,
        mlp_size=mlp_size,
        dtype=dtype,
        quant_ctx=quant_ctx,
    )

    mlp_out = add_all_reduce_sum(network, mlp_out, weights)
    mlp_residual = network.add_elementwise(hidden_after_attn, mlp_out, trt.ElementWiseOperation.SUM)

    return {
        "hidden": mlp_residual.get_output(0),
        "present_conv": present_conv,
        "present_ssm": present_ssm,
    }


def _add_deltanet_mixer_step(
    network: trt.INetworkDefinition,
    *,
    qkv: trt.ITensor,
    a_raw: trt.ITensor,
    b_raw: trt.ITensor,
    conv_state_in: trt.ITensor,
    ssm_state_in: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    d_inner: int,
    d_conv: int,
    conv_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: np.dtype,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """Conv step and delta-rule update for one token: ``(output [1, d_inner], conv, ssm)``."""
    qk_dim = num_kv_heads * head_dim  # Q and K dimension before Compact GQA/MQA K/V

    # ===== 3. Conv1d step on QKV =====
    # conv_state_in: [conv_dim, d_conv]
    # qkv: [1, conv_dim] -> [conv_dim, 1]
    qkv_col = network.add_shuffle(qkv)
    qkv_col.reshape_dims = (conv_dim, 1)

    if d_conv > 1:
        slice_layer = network.add_slice(
            conv_state_in, start=(0, 1), shape=(conv_dim, d_conv - 1), stride=(1, 1)
        )
        new_conv_state = network.add_concatenation(
            [slice_layer.get_output(0), qkv_col.get_output(0)]
        )
        new_conv_state.axis = 1
        present_conv = new_conv_state.get_output(0)
    else:
        present_conv = qkv_col.get_output(0)

    conv_w = graph_ops.add_constant(
        network, (conv_dim, d_conv), weights[f"{prefix}.conv1d_weight"], dtype=dtype
    )
    conv_prod = network.add_elementwise(present_conv, conv_w, trt.ElementWiseOperation.PROD)
    conv_sum = network.add_reduce(
        conv_prod.get_output(0), trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
    )
    conv_flat = network.add_shuffle(conv_sum.get_output(0))
    conv_flat.reshape_dims = (1, conv_dim)
    conv_out = graph_ops.add_bias_sum(
        network, conv_flat.get_output(0), conv_dim, weights[f"{prefix}.conv1d_bias"], dtype=dtype
    )
    qkv_activated = graph_ops.add_activation(network, conv_out, "silu", dtype=dtype)

    # ===== 4. Split Q, K, V from activated output =====
    offset = 0
    q_slice = network.add_slice(qkv_activated, start=(0, offset), shape=(1, qk_dim), stride=(1, 1))
    q_raw_t = q_slice.get_output(0)
    offset += qk_dim

    k_slice = network.add_slice(qkv_activated, start=(0, offset), shape=(1, qk_dim), stride=(1, 1))
    k_raw_t = k_slice.get_output(0)
    offset += qk_dim

    v_slice = network.add_slice(qkv_activated, start=(0, offset), shape=(1, d_inner), stride=(1, 1))
    v_raw = v_slice.get_output(0)

    # ===== 5. L2-normalize Q and K =====
    # Reshape to [num_kv_heads, head_dim], normalize per-head, reshape back
    q_heads_in = network.add_shuffle(q_raw_t)
    q_heads_in.reshape_dims = (num_kv_heads, head_dim)
    q_normed = graph_ops.add_l2_norm(network, q_heads_in.get_output(0), 1, eps=1e-6, dtype=dtype)

    k_heads_in = network.add_shuffle(k_raw_t)
    k_heads_in.reshape_dims = (num_kv_heads, head_dim)
    k_normed = graph_ops.add_l2_norm(network, k_heads_in.get_output(0), 1, eps=1e-6, dtype=dtype)

    # ===== 6. keep compact Q,K from num_kv_heads -> num_heads =====
    heads_per_group = num_heads // num_kv_heads

    if heads_per_group > 1:
        # Q: [num_kv_heads, head_dim] -> [num_kv_heads, 1, head_dim] ->
        #    tile -> [num_kv_heads, heads_per_group, head_dim] ->
        #    [num_heads, head_dim]
        q_3d = network.add_shuffle(q_normed)
        q_3d.reshape_dims = (num_kv_heads, 1, head_dim)
        tile_ones = graph_ops.add_constant(
            network,
            (1, heads_per_group, 1),
            np.ones((1, heads_per_group, 1), dtype=dtype),
            dtype=dtype,
        )
        q_tiled = network.add_elementwise(
            q_3d.get_output(0), tile_ones, trt.ElementWiseOperation.PROD
        )
        q_expanded_s = network.add_shuffle(q_tiled.get_output(0))
        q_expanded_s.reshape_dims = (num_heads, head_dim)
        q_expanded = q_expanded_s.get_output(0)

        k_3d = network.add_shuffle(k_normed)
        k_3d.reshape_dims = (num_kv_heads, 1, head_dim)
        k_tiled = network.add_elementwise(
            k_3d.get_output(0), tile_ones, trt.ElementWiseOperation.PROD
        )
        k_t_s = network.add_shuffle(k_tiled.get_output(0))
        k_t_s.reshape_dims = (num_heads, head_dim)
        k_t = k_t_s.get_output(0)
    else:
        q_expanded = q_normed
        k_t = k_normed

    # V: [1, d_inner] -> [num_heads, head_dim]
    v_heads = network.add_shuffle(v_raw)
    v_heads.reshape_dims = (num_heads, head_dim)
    v_t = v_heads.get_output(0)

    # ===== 7. Compute decay: -exp(A_log) * softplus(a + dt_bias) per head =====
    # Transformers performs the decay and recurrent rule in FP32 even when
    # the model projections use FP16.  Keeping these tensors in the model
    # storage dtype quantizes the persistent state again on every token.
    recurrent_dtype = trt.float32

    def recurrent_cast(tensor: trt.ITensor) -> trt.ITensor:
        if tensor.dtype == recurrent_dtype:
            return tensor
        return network.add_cast(tensor, recurrent_dtype).get_output(0)

    # A: [num_heads] (precomputed as -exp(A_log))
    A_const = graph_ops.add_constant(
        network, (1, num_heads), weights[f"{prefix}.A"], dtype=np.float32
    )

    # dt_bias: [num_heads]
    dt_bias_const = graph_ops.add_constant(
        network, (1, num_heads), weights[f"{prefix}.dt_bias"], dtype=np.float32
    )
    a_biased = network.add_elementwise(
        recurrent_cast(a_raw), dt_bias_const, trt.ElementWiseOperation.SUM
    )

    # softplus(a + dt_bias): log(1 + exp(x))
    a_exp = network.add_unary(a_biased.get_output(0), trt.UnaryOperation.EXP)
    one = graph_ops.add_constant(
        network, (1, 1), np.array([1.0], dtype=np.float32), dtype=np.float32
    )
    a_exp_p1 = network.add_elementwise(a_exp.get_output(0), one, trt.ElementWiseOperation.SUM)
    a_softplus = network.add_unary(a_exp_p1.get_output(0), trt.UnaryOperation.LOG)

    # decay = A * softplus(...) per head: [1, num_heads]
    decay_flat = network.add_elementwise(
        A_const, a_softplus.get_output(0), trt.ElementWiseOperation.PROD
    )
    # exp(decay) for the state update: [1, num_heads] -> [num_heads, 1, 1]
    decay_reshaped = network.add_shuffle(decay_flat.get_output(0))
    decay_reshaped.reshape_dims = (num_heads, 1, 1)
    decay_exp = network.add_unary(decay_reshaped.get_output(0), trt.UnaryOperation.EXP)

    # ===== 8. Compute beta: sigmoid(b) per head =====
    # b_raw: [1, num_heads]
    beta = network.add_activation(b_raw, trt.ActivationType.SIGMOID)
    # [1, num_heads] -> [num_heads, 1]
    beta_reshaped = network.add_shuffle(recurrent_cast(beta.get_output(0)))
    beta_reshaped.reshape_dims = (num_heads, 1)

    # ===== 9. Delta rule state update =====
    # HF state layout: [H, K_dim, V_dim]
    # ssm_state_in: [num_heads, head_dim, head_dim]  (K on axis -2, V on axis -1)
    # k: [num_heads, head_dim], q: [num_heads, head_dim], v: [num_heads, head_dim]

    # 9a. Decay state first: state = state * exp(g)
    decayed_state = network.add_elementwise(
        decay_exp.get_output(0), recurrent_cast(ssm_state_in), trt.ElementWiseOperation.PROD
    )

    # 9b. kv_mem = state^T @ k: read old value for this key
    # [H, V, K] @ [H, K, 1] = [H, V, 1]  (transpose state to swap K/V axes)
    k_recurrent = recurrent_cast(k_t)
    v_recurrent = recurrent_cast(v_t)
    q_recurrent = recurrent_cast(q_expanded)

    k_col = network.add_shuffle(k_recurrent)
    k_col.reshape_dims = (num_heads, head_dim, 1)
    kv_old_3d = network.add_matrix_multiply(
        decayed_state.get_output(0),
        trt.MatrixOperation.TRANSPOSE,
        k_col.get_output(0),
        trt.MatrixOperation.NONE,
    )
    kv_old = network.add_shuffle(kv_old_3d.get_output(0))
    kv_old.reshape_dims = (num_heads, head_dim)

    # 9c. delta = (v - kv_mem) * beta
    v_minus_old = network.add_elementwise(
        v_recurrent, kv_old.get_output(0), trt.ElementWiseOperation.SUB
    )
    v_delta = network.add_elementwise(
        v_minus_old.get_output(0), beta_reshaped.get_output(0), trt.ElementWiseOperation.PROD
    )

    # 9d. state_new = decayed_state + outer(k, delta)
    # outer: k[:, :, None] * delta[:, None, :] = [H, K, 1] @ [H, 1, V] = [H, K, V]
    k_col2 = network.add_shuffle(k_recurrent)
    k_col2.reshape_dims = (num_heads, head_dim, 1)
    v_delta_row = network.add_shuffle(v_delta.get_output(0))
    v_delta_row.reshape_dims = (num_heads, 1, head_dim)
    outer_prod = network.add_matrix_multiply(
        k_col2.get_output(0),
        trt.MatrixOperation.NONE,
        v_delta_row.get_output(0),
        trt.MatrixOperation.NONE,
    )

    new_state = network.add_elementwise(
        decayed_state.get_output(0), outer_prod.get_output(0), trt.ElementWiseOperation.SUM
    )
    present_ssm = new_state.get_output(0)

    # 9e. output = state_new^T @ (q * scale)
    # HF applies: query *= 1/sqrt(k_dim)
    q_scale = graph_ops.add_constant(
        network, (1, 1), np.array([1.0 / np.sqrt(head_dim)], dtype=np.float32), dtype=np.float32
    )
    q_scaled = network.add_elementwise(q_recurrent, q_scale, trt.ElementWiseOperation.PROD)
    # [H, V, K] @ [H, K, 1] = [H, V, 1]
    q_col = network.add_shuffle(q_scaled.get_output(0))
    q_col.reshape_dims = (num_heads, head_dim, 1)
    output_3d = network.add_matrix_multiply(
        present_ssm, trt.MatrixOperation.TRANSPOSE, q_col.get_output(0), trt.MatrixOperation.NONE
    )
    output_flat = network.add_shuffle(output_3d.get_output(0))
    output_flat.reshape_dims = (1, d_inner)


    return output_flat.get_output(0), present_conv, present_ssm


def _add_deltanet_mixer_rows(
    network: trt.INetworkDefinition,
    *,
    qkv: trt.ITensor,
    a_raw: trt.ITensor,
    b_raw: trt.ITensor,
    conv_state_in: trt.ITensor,
    ssm_state_in: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    d_inner: int,
    d_conv: int,
    conv_dim: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: np.dtype,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """Conv and delta rule over ``S`` rows in one launch: ``(output [S, d_inner], conv, ssm)``.

    Same arithmetic as :func:`_add_deltanet_mixer_step` applied token by token;
    the recurrence runs as one chunk (see :mod:`.deltanet_rows`).
    """
    qk_dim = num_kv_heads * head_dim

    def shuffle(tensor, reshape=None, transpose=None):
        layer = network.add_shuffle(tensor)
        if transpose is not None:
            layer.first_transpose = transpose
        if reshape is not None:
            layer.reshape_dims = reshape
        return layer.get_output(0)

    def fp32(tensor):
        return tensor if tensor.dtype == trt.float32 else network.add_cast(tensor, trt.float32).get_output(0)

    conv_w = graph_ops.add_constant(
        network, (conv_dim, d_conv), weights[f"{prefix}.conv1d_weight"], dtype=dtype
    )
    conv_rows, present_conv = deltanet_rows.add_short_conv_rows(
        network,
        inputs=qkv,
        conv_state=conv_state_in,
        weight=conv_w,
        channels=conv_dim,
        kernel=d_conv,
    )
    conv_out = graph_ops.add_bias_sum(
        network, conv_rows, conv_dim, weights[f"{prefix}.conv1d_bias"], dtype=dtype,
    )
    activated = graph_ops.add_activation(network, conv_out, "silu", dtype=dtype)
    rows = deltanet_rows.row_count(network, activated)

    def columns(offset, width):
        return deltanet_rows.dynamic_slice(network, activated, (0, offset), (rows, width))

    q_normed = graph_ops.add_l2_norm(
        network, shuffle(columns(0, qk_dim), reshape=(-1, num_kv_heads, head_dim)), 2,
        eps=1e-6, dtype=dtype,
    )
    k_normed = graph_ops.add_l2_norm(
        network, shuffle(columns(qk_dim, qk_dim), reshape=(-1, num_kv_heads, head_dim)), 2,
        eps=1e-6, dtype=dtype,
    )
    heads_per_group = num_heads // num_kv_heads

    def expand_heads(tensor):
        # [S, kv_heads, D] -> [S, heads, D], head = kv_head * heads_per_group + g.
        if heads_per_group == 1:
            return tensor
        tile = graph_ops.add_constant(
            network, (1, 1, heads_per_group, 1),
            np.ones((1, 1, heads_per_group, 1), dtype=dtype), dtype=dtype,
        )
        tiled = network.add_elementwise(
            shuffle(tensor, reshape=(-1, num_kv_heads, 1, head_dim)), tile,
            trt.ElementWiseOperation.PROD,
        ).get_output(0)
        return shuffle(tiled, reshape=(-1, num_heads, head_dim))

    def head_major(tensor):
        return shuffle(fp32(tensor), transpose=(1, 0, 2))  # [H, S, D]

    q_scale = graph_ops.add_constant(
        network, (1, 1, 1), np.array([[[1.0 / np.sqrt(head_dim)]]], dtype=np.float32),
        dtype=np.float32,
    )
    q_heads = network.add_elementwise(
        head_major(expand_heads(q_normed)), q_scale, trt.ElementWiseOperation.PROD
    ).get_output(0)
    k_heads = head_major(expand_heads(k_normed))
    v_heads = head_major(shuffle(columns(2 * qk_dim, d_inner), reshape=(-1, num_heads, head_dim)))

    # Decay g = A * softplus(a + dt_bias) and beta = sigmoid(b), FP32, [H, S].
    a_const = graph_ops.add_constant(network, (1, num_heads), weights[f"{prefix}.A"], dtype=np.float32)
    dt_bias = graph_ops.add_constant(
        network, (1, num_heads), weights[f"{prefix}.dt_bias"], dtype=np.float32
    )
    biased = network.add_elementwise(fp32(a_raw), dt_bias, trt.ElementWiseOperation.SUM).get_output(0)
    one = graph_ops.add_constant(network, (1, 1), np.array([1.0], dtype=np.float32), dtype=np.float32)
    softplus = network.add_unary(
        network.add_elementwise(
            network.add_unary(biased, trt.UnaryOperation.EXP).get_output(0), one,
            trt.ElementWiseOperation.SUM,
        ).get_output(0),
        trt.UnaryOperation.LOG,
    ).get_output(0)
    decay = network.add_elementwise(a_const, softplus, trt.ElementWiseOperation.PROD).get_output(0)
    beta = fp32(network.add_activation(b_raw, trt.ActivationType.SIGMOID).get_output(0))

    outputs, present_ssm = deltanet_rows.add_chunked_delta_rule(
        network,
        q=q_heads,
        k=k_heads,
        v=v_heads,
        g=shuffle(decay, transpose=(1, 0)),
        beta=shuffle(beta, transpose=(1, 0)),
        state=fp32(ssm_state_in),
        num_heads=num_heads,
        head_dim=head_dim,
    )
    return shuffle(outputs, transpose=(1, 0, 2), reshape=(-1, d_inner)), present_conv, present_ssm


def _add_media_attention(network, q, k, v, mask, num_heads, kv_heads, head_dim, window):
    """Single-token grouped attention with explicit MRoPE data dependencies.

    Dynamically assembled MRoPE rows can expose an unsupported combined
    IRotaryEmbedding/IAttention graph to the compiler. Express the same grouped
    dot-product/softmax math directly; TensorRT still owns fusion and lowering.
    No device/version branch, tactic restriction or GPU helper is involved.
    """
    def reshape(tensor, shape):
        layer = network.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def cast(tensor, dtype):
        return tensor if tensor.dtype == dtype else network.add_cast(tensor, dtype).get_output(0)

    work_dtype = q.dtype
    queries = graph_ops.reshape_rows_to_heads_4d(network, q, num_heads, head_dim, 1)
    keys = graph_ops.reshape_rows_to_heads_4d(network, k, kv_heads, head_dim, window)
    values = graph_ops.reshape_rows_to_heads_4d(network, v, kv_heads, head_dim, window)
    scale = graph_ops.add_constant(network, (1, 1, 1, 1), np.array([[[[head_dim ** -0.5]]]], np.float32))
    # Preserve the existing attention contract's compute-dtype Q pre-scale.
    queries = network.add_elementwise(queries, cast(scale, work_dtype), trt.ElementWiseOperation.PROD).get_output(0)
    queries = reshape(queries, (1, kv_heads, num_heads // kv_heads, 1, head_dim))
    keys = reshape(keys, (1, kv_heads, 1, window, head_dim))
    values = reshape(values, (1, kv_heads, 1, window, head_dim))
    scores = network.add_matrix_multiply(cast(queries, trt.float32), trt.MatrixOperation.NONE,
                                         cast(keys, trt.float32), trt.MatrixOperation.TRANSPOSE).get_output(0)
    scores = network.add_elementwise(scores, reshape(cast(mask, trt.float32), (1, 1, 1, 1, window)),
                                      trt.ElementWiseOperation.SUM).get_output(0)
    softmax = network.add_softmax(scores)
    softmax.axes = 1 << 4
    probabilities = cast(softmax.get_output(0), work_dtype)
    context = network.add_matrix_multiply(cast(probabilities, trt.float32), trt.MatrixOperation.NONE,
                                          cast(values, trt.float32), trt.MatrixOperation.NONE).get_output(0)
    return reshape(cast(context, work_dtype), (1, num_heads * head_dim))


def _add_media_attention_rows(network, q, k, v, mask, num_heads, kv_heads, head_dim):
    """Grouped attention of ``S`` media prompt rows over the cache plus their own rows (prefill).

    The arithmetic of :func:`_add_media_attention` (compute-dtype Q pre-scale, FP32 scores and softmax,
    FP32 context) for the per-row MRoPE tables of a prefill chunk. ``mask`` is ``[S, cache + S]`` and holds
    the causal prefix of every row.
    """
    def reshape(tensor, shape):
        layer = network.add_shuffle(tensor)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def transpose(tensor, order):
        layer = network.add_shuffle(tensor)
        layer.first_transpose = order
        return layer.get_output(0)

    def cast(tensor, dtype):
        return tensor if tensor.dtype == dtype else network.add_cast(tensor, dtype).get_output(0)

    work_dtype = q.dtype
    groups = num_heads // kv_heads
    scale = graph_ops.add_constant(network, (1, 1, 1), np.array([[[head_dim ** -0.5]]], np.float32))
    queries = network.add_elementwise(reshape(q, (-1, num_heads, head_dim)), cast(scale, work_dtype),
                                      trt.ElementWiseOperation.PROD).get_output(0)
    # [S, H, D] -> [kv, g, S, D]; keys/values [W, kv, D] -> [kv, 1, W, D].
    queries = transpose(reshape(queries, (-1, kv_heads, groups, head_dim)), (1, 2, 0, 3))
    keys = transpose(reshape(k, (-1, kv_heads, 1, head_dim)), (1, 2, 0, 3))
    values = transpose(reshape(v, (-1, kv_heads, 1, head_dim)), (1, 2, 0, 3))
    scores = network.add_matrix_multiply(cast(queries, trt.float32), trt.MatrixOperation.NONE,
                                         cast(keys, trt.float32), trt.MatrixOperation.TRANSPOSE).get_output(0)
    # [S, W] -> [1, 1, S, W]: both sizes are runtime dimensions.
    mask_shape = network.add_concatenation([
        graph_ops.add_constant(network, (2,), np.ones(2, np.int64), dtype=np.int64),
        network.add_shape(mask).get_output(0),
    ]).get_output(0)
    mask_4d = network.add_shuffle(cast(mask, trt.float32))
    mask_4d.set_input(1, mask_shape)
    scores = network.add_elementwise(scores, mask_4d.get_output(0), trt.ElementWiseOperation.SUM).get_output(0)
    softmax = network.add_softmax(scores)
    softmax.axes = 1 << 3
    probabilities = cast(softmax.get_output(0), work_dtype)
    context = network.add_matrix_multiply(cast(probabilities, trt.float32), trt.MatrixOperation.NONE,
                                          cast(values, trt.float32), trt.MatrixOperation.NONE).get_output(0)
    # [kv, g, S, D] -> [S, kv, g, D] -> [S, H * D]
    return reshape(transpose(cast(context, work_dtype), (2, 0, 1, 3)), (-1, num_heads * head_dim))


def _add_full_attention_layer(
    *,
    network: trt.INetworkDefinition,
    hidden: trt.ITensor,
    cache_k: trt.ITensor,
    cache_v: trt.ITensor,
    attention_mask: trt.ITensor | None,
    position_id: trt.ITensor,
    cos_half_tensor: trt.ITensor,
    sin_half_tensor: trt.ITensor,
    eps_tensor: trt.ITensor,
    weights: WeightDict,
    prefix: str,
    hidden_size: int,
    attn_size: int,
    kv_attention_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_embedding_dim: int,
    max_cache_length: int,
    mlp_size: int,
    media_attention: bool = False,
    dtype: np.dtype = np.float32,
    quant_ctx: Qwen35QuantContext | None = None,
    sequence_length: int | None = 1,
    cache_write_idx: trt.ITensor | None = None,
    kv_len: trt.ITensor | None = None,
) -> dict[str, trt.ITensor]:
    """Add one full self-attention layer with output gating.

    Qwen3.5 full attention has:
      - QK-norm with (1+weight) centering
      - Partial RoPE (25% of dims)
      - Output gating: context * sigmoid(gate) BEFORE o_proj
      - SwiGLU MLP after attention

    ``sequence_length`` is the query row count, or None for ``S`` runtime rows
    attending over the cache plus their own causal prefix.

    Returns: {hidden, present_k, present_v}
    """
    attention_window = max_cache_length + 1
    rows = -1 if sequence_length is None else sequence_length
    kv_rows = None if sequence_length is None else max_cache_length + sequence_length

    # Pre-attention norm
    normed = graph_blocks.apply_norm(
        network,
        hidden,
        hidden_size,
        weights[f"{prefix}.input_norm"],
        weights.get(f"{prefix}.input_norm_beta"),
        eps_tensor,
        "rmsnorm",
        dtype=dtype,
    )

    # QKV projections
    q = _projection(
        network, normed, hidden_size, attn_size, weights, f"{prefix}.w_q", dtype=dtype, quant_ctx=quant_ctx
    )
    k = _projection(
        network, normed, hidden_size, kv_attention_size, weights, f"{prefix}.w_k", dtype=dtype, quant_ctx=quant_ctx
    )
    v = _projection(
        network, normed, hidden_size, kv_attention_size, weights, f"{prefix}.w_v", dtype=dtype, quant_ctx=quant_ctx
    )

    # Per-head QK norm
    q_norm = weights.get(f"{prefix}.q_norm")
    if q_norm is not None:
        q = graph_ops.add_rms_norm_per_head(
            network, q, num_heads, head_dim, q_norm, eps_tensor, dtype=dtype,
            sequence_length=sequence_length,
        )
    k_norm = weights.get(f"{prefix}.k_norm")
    if k_norm is not None:
        k = graph_ops.add_rms_norm_per_head(
            network, k, num_kv_heads, head_dim, k_norm, eps_tensor, dtype=dtype,
            sequence_length=sequence_length,
        )

    # Native RoPE
    q = graph_ops.add_apply_rope_native(
        network,
        q,
        num_heads,
        head_dim,
        cos_half_tensor,
        sin_half_tensor,
        position_id,
        rotary_embedding_dim,
        sequence_length=sequence_length,
    )
    k = graph_ops.add_apply_rope_native(
        network,
        k,
        num_kv_heads,
        head_dim,
        cos_half_tensor,
        sin_half_tensor,
        position_id,
        rotary_embedding_dim,
        sequence_length=sequence_length,
    )

    if cache_write_idx is not None and kv_len is not None:
        context_flat, present_k, present_v = graph_ops.add_native_kv_attention(
            network,
            q,
            k,
            v,
            cache_k,
            cache_v,
            cache_write_idx,
            kv_len,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            q_seq=sequence_length,
            causal=True,
            tag=prefix,
        )
    else:
        # Q stays in compute precision for one-token decoding. K/V are stored
        # after RoPE, and the current entry uses the same E4M3 grid as the cache.
        scales = weights.get(f"{prefix}.kv_scales")
        if scales is not None:
            present_k, k, cache_k = prepare_fp8_cache(network, k, cache_k, scales[0])
            present_v, v, cache_v = prepare_fp8_cache(network, v, cache_v, scales[1])
        else:
            present_k, present_v = k, v

        # Reshape K, V for concatenation
        k_reshape = network.add_shuffle(k)
        k_reshape.reshape_dims = (rows, kv_attention_size)
        v_reshape = network.add_shuffle(v)
        v_reshape.reshape_dims = (rows, kv_attention_size)

        # Concatenate with cache
        all_k = network.add_concatenation([cache_k, k_reshape.get_output(0)])
        all_k.axis = 0
        all_v = network.add_concatenation([cache_v, v_reshape.get_output(0)])
        all_v.axis = 0

        mask_4d = graph_ops.add_2d_mask_to_4d(network, attention_mask)
        if media_attention and sequence_length is None:
            context_flat = _add_media_attention_rows(network, q, all_k.get_output(0), all_v.get_output(0),
                                                     attention_mask, num_heads, num_kv_heads, head_dim)
        elif media_attention:
            context_flat = _add_media_attention(network, q, all_k.get_output(0), all_v.get_output(0),
                                                mask_4d, num_heads, num_kv_heads, head_dim, attention_window)
        else:
            context_flat = graph_ops.add_attention_from_rows(
                network,
                q,
                all_k.get_output(0),
                all_v.get_output(0),
                num_heads=num_heads,
                head_dim=head_dim,
                num_kv_heads=num_kv_heads,
                q_seq=sequence_length,
                kv_seq=kv_rows,
                mask=mask_4d,
            )

    # Gate: applied BEFORE o_proj (HF order)
    gate_attn_w = weights.get(f"{prefix}.w_gate_attn")
    attn_out = context_flat
    if gate_attn_w is not None:
        gate = _projection(
            network,
            normed,
            hidden_size,
            attn_size,
            weights,
            f"{prefix}.w_gate_attn",
            dtype=dtype,
            quant_ctx=quant_ctx,
        )
        gate_sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID)
        gated = network.add_elementwise(
            attn_out, gate_sigmoid.get_output(0), trt.ElementWiseOperation.PROD
        )
        attn_out = gated.get_output(0)

    # Output projection (AFTER gate)
    attn_out = _projection(
        network, attn_out, attn_size, hidden_size, weights, f"{prefix}.w_o", dtype=dtype, quant_ctx=quant_ctx
    )

    # Row-parallel projection is reduced before the replicated residual.
    attn_out = add_all_reduce_sum(network, attn_out, weights)
    residual = network.add_elementwise(hidden, attn_out, trt.ElementWiseOperation.SUM)
    hidden_after_attn = residual.get_output(0)

    # Post-attention norm + SwiGLU MLP + residual
    post_normed = graph_ops.add_rms_norm(
        network,
        hidden_after_attn,
        hidden_size,
        weights[f"{prefix}.post_attn_norm"],
        eps_tensor,
        dtype=dtype,
    )

    mlp_out = graph_blocks.add_swiglu_mlp(
        network,
        post_normed,
        weights=weights,
        prefix=prefix,
        hidden_size=hidden_size,
        mlp_size=mlp_size,
        dtype=dtype,
        quant_ctx=quant_ctx,
    )

    mlp_out = add_all_reduce_sum(network, mlp_out, weights)
    mlp_residual = network.add_elementwise(hidden_after_attn, mlp_out, trt.ElementWiseOperation.SUM)

    return {
        "hidden": mlp_residual.get_output(0),
        "present_k": present_k,
        "present_v": present_v,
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


def _runtime_config(model_dir: Path, config: ModelConfig, model: _Qwen35Model, **updates) -> dict:
    runtime = model.get_bundle_config_overrides(config)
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
    """Select complete-network offload or preserve the native Qwen3.5 builder."""
    from .build_request import coerce_request

    request = coerce_request(request)
    if request.mtp_seq_len is not None:
        raise NotImplementedError("Qwen3.5 does not support MTP speculative decoding")

    from .edge_llm.config import Qwen35BuildRequest
    from .edge_llm.dispatch import build_paired

    if isinstance(request, Qwen35BuildRequest) and request.execution is not None:
        build_paired(request, writer, request.execution)
        return
    from .edge_llm.dispatch import build as dispatch_build


    dispatch_build(request, writer, _build_native)


# Share of GPU memory that the decode and prefill engines' weights may take together.
_TWO_ENGINE_MEMORY_FRACTION = 0.8


def _require_two_engines_fit(engine_bytes: int, gpu_bytes: int | None) -> None:
    """Fail the build when the prefill engine does not fit beside the decode engine.

    ``engine_bytes`` is the serialized decode engine; the prefill engine carries the same weights. Prompts never
    fall back to the decode engine one token at a time to save memory. An unknown GPU capacity builds both engines.
    """
    if gpu_bytes is None or 2 * engine_bytes <= gpu_bytes * _TWO_ENGINE_MEMORY_FRACTION:
        return
    raise ValueError(
        f"qwen3_5: the decode and prefill engines need about {2 * engine_bytes / 1024**3:.0f} GiB "
        f"and the GPU has {gpu_bytes / 1024**3:.0f} GiB; use a GPU with more memory or a smaller checkpoint")


def _gpu_memory_bytes() -> int | None:
    """Total memory of the current CUDA device, or None when no device can be queried."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)


def _build_native(request: "BuildRequest", writer: "BundleWriter", *, require_mtp: bool = False,
                  draft_dir: Path | None = None, draft_variant: str = "dflash") -> None:
    """Build one Qwen3.5 hybrid bundle through family-owned code only."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("qwen3_5 does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("qwen3_5 does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("qwen3_5 does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("qwen3_5 does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("qwen3_5 does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    visual = request.task in {"vision_language_generation", "images_text_to_text", "video_text_to_text", "image_video_text_to_text"}
    if request.task != "text_generation" and not visual:
        raise ValueError("Unsupported Qwen3.5 native task")

    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if str(config.model_type).lower() not in {"qwen3_5", "qwen3.5"}:
        raise ValueError(f"Qwen3.5 does not support model_type={config.model_type!r}")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16"}:
        raise ValueError("Qwen3.5 precision must be fp32 or fp16")
    if visual and precision != "fp16":
        raise ValueError("Qwen3.5 native media requires the admitted FP16 precision")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 4096 if visual and draft_dir is None else 256),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("Qwen3.5 max_sequence_length exceeds checkpoint context capacity")
    if request.tensor_parallel_size not in {1, 2}:
        raise ValueError("Qwen3.5 native tensor parallel size must be one or two")
    # Preserve the existing explicit NVFP4 API for checkpoints that predate
    # ModelOpt metadata. Prepared exports retain their own complete projection
    # and KV-scale contract, including source exclusions and speculative heads.
    text_config = config.raw.get("text_config", config.raw)
    has_quant_metadata = (
        "quantization_config" in config.raw or "quantization_config" in text_config
        or (model_dir / "hf_quant_config.json").is_file()
    )
    quant_ctx = None
    if (not has_quant_metadata and request.quantization in {"nvfp4", "fp8"}
            and not require_mtp and draft_dir is None):
        # nvfp4: checkpoint already holds NVFP4 weights without ModelOpt metadata.
        # fp8: the original BF16 checkpoint is quantized at build time.
        if precision != "fp16" or request.fp32_layers:
            raise ValueError(
                f"Qwen3.5 {request.quantization} builds require FP16 without FP32-layer overrides"
            )
        quant_ctx = calibrate_qwen35(
            model_dir, graph_ops, request.quantization,
            layer_types=_parse_layer_types(text_config.get("layer_types", ["linear"] * config.num_hidden_layers)),
            num_heads=config.num_attention_heads, head_dim=config.head_dim, config=config,
        )
        quantization = request.quantization
    else:
        quantization = prepared_format(model_dir, config.raw, request.quantization)
        if quantization == "none" and is_nvfp4_checkpoint(model_dir):
            raise ValueError("this checkpoint stores NVFP4 weights; build it with --quantization nvfp4")
    if request.tensor_parallel_size == 2 and (
        precision != "fp16" or quantization != "none" or request.fp32_layers or require_mtp
    ):
        raise ValueError("Qwen3.5 native TP2 requires original FP16 weights without speculation or precision overrides")
    if require_mtp and (quantization not in {"none", "nvfp4"} or request.fp32_layers):
        raise ValueError("Native Qwen3.5 MTP requires original/NVFP4 without per-layer precision overrides")
    if require_mtp and max_sequence_length <= 4:
        raise ValueError("Native Qwen3.5 MTP context must exceed four verification positions")
    if quantization != "none":
        if precision != "fp16" or request.fp32_layers:
            raise ValueError("Prepared Qwen3.5 requires FP16 compute without FP32-layer overrides")
        if quant_ctx is None or quantization != "fp8":
            # Build-time FP8 reads the original checkpoint; only prepared formats use the prepared reader.
            config.raw["_prepared_quantization"] = quantization

    draft_config = None
    if draft_dir is not None:
        from .draft import DraftConfig
        if (precision != "fp16" or request.tensor_parallel_size != 1 or require_mtp
                or request.fp32_layers or request.graph_transform is not None
                or quantization not in {"none", "nvfp4"}):
            raise ValueError("Qwen3.5 DFlash requires original/NVFP4 FP16 TP1 without MTP or graph overrides")
        draft_raw = json.loads((draft_dir / "config.json").read_text(encoding="utf-8"))
        draft_config = DraftConfig.from_dict(
            draft_raw, config.raw.get("text_config", config.raw), draft_variant)
        if prepared_format(draft_dir, draft_raw, None, allow_sidecar_only=True) != quantization:
            raise ValueError("Qwen3.5 DFlash target and draft quantization must match")
        draft_capacity = draft_raw.get("max_position_embeddings")
        if type(draft_capacity) is not int or not 16 < max_sequence_length <= draft_capacity:
            raise ValueError("Qwen3.5 DFlash context exceeds draft capacity or block minimum")

    visual_config = visual_metadata = None
    if visual:
        from .native_media import native_media_metadata
        visual_config, visual_metadata = native_media_metadata(
            model_dir, config.raw, config.hidden_size, max_sequence_length, precision)
    model = _Qwen35Model()
    config.raw["_model_dir"] = str(model_dir)
    config.raw["_fp32_layers"] = list(request.fp32_layers)
    config.raw["_resolved_build_precision"] = precision
    readers = _open_safetensors(model_dir, prepared=True)
    weights = model.load_weights(str(model_dir), config, quant_ctx, readers=readers,
                                 compact_fp16=request.tensor_parallel_size == 2)
    if require_mtp and weights.get("_fp8_kv_cache", False):
        raise ValueError("Native Qwen3.5 MTP does not support FP8 KV cache")
    writer.set_header(family="qwen3_5", task=request.task, backend=request.backend)
    if request.tensor_parallel_size == 2:
        _build_tensor_parallel(request, writer, model_dir, config, model, weights,
                               max_sequence_length, visual_config, visual_metadata, readers)
        return
    if require_mtp:
        model._load_mtp_weights(readers, weights, config)
    # Single-GPU bundles without MTP or a draft use one dual-profile engine
    # (dynamic GDN BYOK prefill + T=1 decode profile) when TVM-FFI BYOK is
    # available, avoiding a second copy of the model weights.
    batched_prefill = not require_mtp and draft_config is None
    dual_profile = batched_prefill and native_kernels.gdn_kernels_available()
    split = batched_prefill and not dual_profile
    layer_types = weights["_layer_types"]
    fp32_attn = any(
        0 <= i < len(layer_types) and layer_types[i] == "attention" for i in request.fp32_layers
    )
    native_kv = (
        dual_profile
        and not visual
        and not weights.get("_fp8_kv_cache", False)
        and not fp32_attn
    )
    # Stage the target before building the other engines; do not retain its serialized bytes.
    target = model.build_engine(
        config,
        weights,
        max_sequence_length,
        precision=precision,
        verbose=bool(request.verbose),
        debug_layer_outputs=False,
        media_inputs=visual,
        quant_ctx=quant_ctx,
        export_hidden_state=require_mtp,
        feature_layers=() if draft_config is None else draft_config.feature_layers,
        prefill_rows=min(DYNAMIC_PREFILL_MAX_TOKENS, max_sequence_length) if dual_profile else None,
        dual_profile=dual_profile,
        dynamic_gdn=dual_profile,
        native_kv=native_kv,
    )
    target_bytes = target.nbytes
    writer.add_bytes("engine.plan", target)
    del target
    if split:
        # Measured on the built target rather than estimated from host weights, whose storage differs from the
        # engine's (FP32 host copies, quantized payloads held outside the weight dict).
        _require_two_engines_fit(target_bytes, _gpu_memory_bytes())
        writer.add_bytes("prefill.plan", model.build_engine(
            config, weights, max_sequence_length, precision=precision,
            verbose=bool(request.verbose), quant_ctx=quant_ctx, media_inputs=visual,
            prefill_rows=PREFILL_MAX_TOKENS,
        ))
    if require_mtp:
        # Preserve the admitted three draft steps plus one target anchor.
        writer.add_bytes("mtp_engine.plan", model.build_mtp_engine(
            config, weights, max_sequence_length + 2, precision=precision,
            verbose=bool(request.verbose), media_inputs=visual,
        ))
        writer.add_bytes("multi_token_engine.plan", model.build_engine_multi_token(
            config, weights, max_sequence_length, 4, precision=precision,
            verbose=bool(request.verbose), media_inputs=visual,
        ))
    if visual:
        from .vision import build_vision_engine, load_vision_weights
        visual_weights = load_vision_weights(model_dir, visual_config, readers=readers)
        visual_plan = build_vision_engine(visual_config, visual_weights,
                                          visual_metadata["max_tokens"] * visual_config.merge ** 2)
        writer.add_bytes("native_visual.plan", visual_plan)
        writer.add_json("native_visual.json", visual_metadata)
    if draft_config is not None:
        from .draft import build_draft_engine, load_draft_weights
        draft_weights = load_draft_weights(draft_dir, draft_config)
        writer.add_bytes("native_draft.plan", build_draft_engine(
            draft_config, draft_weights, weights["embedding"], weights["w_lm_head"],
            max_sequence_length, verbose=bool(request.verbose)))
        writer.add_json("native_paired.json", {
            "schema_version": 1,
            "execution_variant": draft_variant,
            "hidden_size": config.hidden_size,
            "vocab_size": config.vocab_size,
            "max_cache_length": max_sequence_length,
            "max_input_length": max_sequence_length,
            "feature_layers": list(draft_config.feature_layers),
            "draft_rows": draft_config.block_size,
            "mask_token_id": draft_config.mask_token,
            "draft_top_k": 4 if draft_variant == "dflash_ddtree" else 1,
            "verify_size": 16,
        })
    writer.add_json(
        "runtime.json",
        _runtime_config(
            model_dir,
            config,
            model,
            precision=precision,
            max_cache_length=max_sequence_length,
            decoder_engine_layout=(
                "dual_profile" if dual_profile else ("split" if split else "single")
            ),
            **({"kv_native": True} if native_kv else {}),
            **({"has_mtp": True, "mtp_num_draft_tokens": 3} if require_mtp else {}),
            **({"kv_cache_quantization": "fp8"} if weights.get("_fp8_kv_cache", False) else {}),
        ),
    )
    for filename in _BUNDLE_FILES:
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())

def _build_tensor_parallel(request, writer, model_dir, config, model, weights,
                           capacity, visual_config, visual_metadata, readers):
    from cuda.bindings import runtime as cuda
    from .parallel import shard_weights

    def check(result):
        status, *values = result
        if status != cuda.cudaError_t.cudaSuccess:
            raise RuntimeError(f"Qwen native TP CUDA operation failed: {status}")
        return values[0] if values else None

    count = check(cuda.cudaGetDeviceCount())
    if count < 2:
        raise RuntimeError("Qwen native TP2 build requires two visible CUDA devices")
    previous = check(cuda.cudaGetDevice())
    visual = visual_config is not None
    visual_weights = None
    if visual:
        from .vision import build_vision_engine, load_vision_weights
        visual_weights = load_vision_weights(model_dir, visual_config, readers=readers)
    try:
        for rank in range(2):
            check(cuda.cudaSetDevice(rank))
            local, shard = shard_weights(config, weights, rank)
            writer.add_bytes(f"engine.rank{rank}.plan", model.build_engine(
                local, shard, capacity, precision="fp16", media_inputs=visual,
                verbose=bool(request.verbose)))
            if visual:
                writer.add_bytes(f"native_visual.rank{rank}.plan", build_vision_engine(
                    visual_config, visual_weights, visual_metadata["max_tokens"] * visual_config.merge ** 2))
            # Do not retain rank 0's copy while allocating rank 1's shard.
            del shard
    finally:
        check(cuda.cudaSetDevice(previous))
    if visual:
        writer.add_json("native_visual.json", visual_metadata)
    writer.add_json("runtime.json", _runtime_config(
        model_dir, config, model, precision="fp16", max_cache_length=capacity,
        decoder_engine_layout="single", has_mtp=False, mtp_num_draft_tokens=0,
        tensor_parallel_size=2))
    for filename in _BUNDLE_FILES:
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
