# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Falcon family plugin — LayerNorm + GELU FC + RoPE + GQA.

Falcon-3 (TII) uses:
  - LayerNorm (with beta) instead of RMSNorm
  - 2-projection MLP (dense_h_to_4h / dense_4h_to_h) with GELU activation
  - RoPE for positional encoding
  - GQA (grouped query attention)
  - Separate Q/K/V projections (no fused QKV)
  - No QKV biases, no output projection bias
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from pathlib import Path

import numpy as np

from .config import ModelConfig
from .checkpoint_mapper import (
    WeightDict,
    _open_torch_checkpoint,
    _load_tensor,
    _has_tensor,
    _transpose_2d,
)
from .parallel import ParallelConfig
from .parallel import normalize_parallel_config
from .dual_profile_decoder_tp_builder import build_dual_profile_tp_decoder_engine
from .standard_decoder_builder import build_standard_decoder_engine


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _FalconModel:
    def load_weights(
        self,
        model_dir: str,
        config: ModelConfig,
    ) -> WeightDict:
        model_dir_path = Path(model_dir)
        readers = _open_torch_checkpoint(model_dir_path)

        hidden = config.hidden_size
        vocab = config.vocab_size
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        num_kv_heads = config.num_key_value_heads
        head_dim = config.head_dim

        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        weights = WeightDict()

        # Detect RW-style naming (falcon-rw-1b uses transformer.* prefix)
        rw_style = _has_tensor(readers, "transformer.word_embeddings.weight")

        # Embedding
        embed_key = (
            "transformer.word_embeddings.weight" if rw_style else "model.embed_tokens.weight"
        )
        embedding = _load_tensor(readers, embed_key)
        assert embedding.shape == (vocab, hidden), (
            f"Embedding shape {embedding.shape} != ({vocab}, {hidden})"
        )
        weights["embedding"] = embedding.astype(np.float32)

        mlp_size = 0
        attention_size = 0

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            if rw_style:
                hf_prefix = f"transformer.h.{layer_idx}"
            else:
                hf_prefix = f"model.layers.{layer_idx}"

            # LayerNorm weights + biases
            # RW models use ln_attn/ln_mlp; Falcon-3 uses input_layernorm/post_attention_layernorm
            if rw_style:
                input_norm_key = f"{hf_prefix}.ln_attn.weight"
                input_norm_beta_key = f"{hf_prefix}.ln_attn.bias"
                post_norm_key = f"{hf_prefix}.ln_mlp.weight"
                post_norm_beta_key = f"{hf_prefix}.ln_mlp.bias"
                # RW may use input_layernorm instead of ln_attn
                if not _has_tensor(readers, input_norm_key):
                    input_norm_key = f"{hf_prefix}.input_layernorm.weight"
                    input_norm_beta_key = f"{hf_prefix}.input_layernorm.bias"
                    post_norm_key = f"{hf_prefix}.post_attention_layernorm.weight"
                    post_norm_beta_key = f"{hf_prefix}.post_attention_layernorm.bias"
            else:
                input_norm_key = f"{hf_prefix}.input_layernorm.weight"
                input_norm_beta_key = f"{hf_prefix}.input_layernorm.bias"
                post_norm_key = f"{hf_prefix}.post_attention_layernorm.weight"
                post_norm_beta_key = f"{hf_prefix}.post_attention_layernorm.bias"

            input_norm = _load_tensor(readers, input_norm_key)
            input_norm_beta = _load_tensor(readers, input_norm_beta_key)
            post_norm = _load_tensor(readers, post_norm_key)
            post_norm_beta = _load_tensor(readers, post_norm_beta_key)

            weights[f"{prefix}.input_norm"] = input_norm.astype(np.float32)
            weights[f"{prefix}.input_norm_beta"] = input_norm_beta.astype(np.float32)
            weights[f"{prefix}.post_attn_norm"] = post_norm.astype(np.float32)
            weights[f"{prefix}.post_attn_norm_beta"] = post_norm_beta.astype(np.float32)

            # Q/K/V projections (separate)
            # RW models use self_attention.query_key_value (fused) or
            # self_attention.{query,key,value}; Falcon-3 uses self_attn.{q,k,v}_proj
            if rw_style:
                attn_prefix = f"{hf_prefix}.self_attention"
                # Check for fused QKV
                fused_qkv_key = f"{attn_prefix}.query_key_value.weight"
                if _has_tensor(readers, fused_qkv_key):
                    fused_qkv = _load_tensor(readers, fused_qkv_key)
                    # Falcon-RW uses HEAD-INTERLEAVED fused QKV layout:
                    # [Q_h0, K_h0, V_h0, Q_h1, K_h1, V_h1, ...]
                    # Shape: [num_heads * 3 * head_dim, hidden]
                    # Reshape to [num_heads, 3, head_dim, hidden] then extract
                    fused_qkv = fused_qkv.reshape(num_heads, 3, head_dim, hidden)
                    q_raw = fused_qkv[:, 0, :, :].reshape(q_dim, hidden)
                    k_raw = fused_qkv[:, 1, :, :].reshape(kv_dim, hidden)
                    v_raw = fused_qkv[:, 2, :, :].reshape(kv_dim, hidden)
                else:
                    q_raw = _load_tensor(readers, f"{attn_prefix}.q_proj.weight")
                    k_raw = _load_tensor(readers, f"{attn_prefix}.k_proj.weight")
                    v_raw = _load_tensor(readers, f"{attn_prefix}.v_proj.weight")
                o_raw = _load_tensor(readers, f"{attn_prefix}.dense.weight")
            else:
                q_raw = _load_tensor(readers, f"{hf_prefix}.self_attn.q_proj.weight")
                k_raw = _load_tensor(readers, f"{hf_prefix}.self_attn.k_proj.weight")
                v_raw = _load_tensor(readers, f"{hf_prefix}.self_attn.v_proj.weight")
                o_raw = _load_tensor(readers, f"{hf_prefix}.self_attn.o_proj.weight")

            if attention_size == 0:
                attention_size = q_raw.shape[0]

            q_t = _transpose_2d(q_raw, "q_proj")
            k_t = _transpose_2d(k_raw, "k_proj")
            v_t = _transpose_2d(v_raw, "v_proj")
            o_t = _transpose_2d(o_raw, "o_proj")

            # Keep compact GQA/MQA K/V

            weights[f"{prefix}.w_q"] = q_t
            weights[f"{prefix}.w_k"] = k_t
            weights[f"{prefix}.w_v"] = v_t
            weights[f"{prefix}.w_o"] = o_t

            # QKV biases (fused or separate)
            if rw_style:
                fused_qkv_bias_key = f"{attn_prefix}.query_key_value.bias"
                if _has_tensor(readers, fused_qkv_bias_key):
                    fused_bias = _load_tensor(readers, fused_qkv_bias_key).astype(np.float32)
                    # Same head-interleaved layout as weight
                    fused_bias = fused_bias.reshape(num_heads, 3, head_dim)
                    weights[f"{prefix}.q_bias"] = fused_bias[:, 0, :].reshape(-1)
                    weights[f"{prefix}.k_bias"] = fused_bias[:, 1, :].reshape(-1)
                    weights[f"{prefix}.v_bias"] = fused_bias[:, 2, :].reshape(-1)
                dense_bias_key = f"{attn_prefix}.dense.bias"
                if _has_tensor(readers, dense_bias_key):
                    weights[f"{prefix}.o_bias"] = _load_tensor(readers, dense_bias_key).astype(
                        np.float32
                    )

            # MLP: Falcon uses dense_h_to_4h / dense_4h_to_h
            if rw_style:
                mlp_prefix = f"{hf_prefix}.mlp"
            else:
                mlp_prefix = f"{hf_prefix}.mlp"
            fc1_raw = _load_tensor(readers, f"{mlp_prefix}.dense_h_to_4h.weight")
            fc2_raw = _load_tensor(readers, f"{mlp_prefix}.dense_4h_to_h.weight")
            if mlp_size == 0:
                mlp_size = fc1_raw.shape[0]

            weights[f"{prefix}.w_fc1"] = _transpose_2d(fc1_raw, "fc1")
            weights[f"{prefix}.w_fc2"] = _transpose_2d(fc2_raw, "fc2")

            # MLP biases (if present)
            fc1_bias_key = f"{mlp_prefix}.dense_h_to_4h.bias"
            fc2_bias_key = f"{mlp_prefix}.dense_4h_to_h.bias"
            if _has_tensor(readers, fc1_bias_key):
                weights[f"{prefix}.fc1_bias"] = _load_tensor(readers, fc1_bias_key).astype(
                    np.float32
                )
            if _has_tensor(readers, fc2_bias_key):
                weights[f"{prefix}.fc2_bias"] = _load_tensor(readers, fc2_bias_key).astype(
                    np.float32
                )

        # Final LayerNorm
        if rw_style:
            final_norm_key = "transformer.ln_f.weight"
            final_norm_beta_key = "transformer.ln_f.bias"
        else:
            final_norm_key = "model.norm.weight"
            final_norm_beta_key = "model.norm.bias"

        if _has_tensor(readers, final_norm_key):
            weights["final_norm"] = _load_tensor(readers, final_norm_key).astype(np.float32)
        else:
            weights["final_norm"] = np.ones(hidden, dtype=np.float32)

        if _has_tensor(readers, final_norm_beta_key):
            weights["final_norm_beta"] = _load_tensor(readers, final_norm_beta_key).astype(
                np.float32
            )

        # LM head
        lm_head_key = "lm_head.weight"
        if _has_tensor(readers, lm_head_key):
            weights["w_out"] = _transpose_2d(_load_tensor(readers, lm_head_key), "lm_head")
        else:
            weights["w_out"] = _transpose_2d(embedding.copy(), "embedding_tied")

        weights["_attention_size"] = attention_size  # type: ignore[assignment]
        weights["_kv_attention_size"] = kv_dim  # type: ignore[assignment]
        weights["_mlp_size"] = mlp_size  # type: ignore[assignment]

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
    ) -> bytes:
        # Falcon-RW models use ALiBi; Falcon-3 uses RoPE
        use_alibi = config.raw.get("alibi", False)
        position_type = "alibi" if use_alibi else "rope"
        alibi_bias_scale = float(1.0 / np.sqrt(max(config.head_dim, 1))) if use_alibi else 1.0
        activation = config.raw.get("activation") or config.hidden_act or "gelu"
        parallel = normalize_parallel_config(parallel_config)
        if parallel.enabled:
            return build_dual_profile_tp_decoder_engine(
                config,
                weights,
                max_cache_length,
                precision=precision,
                quant_ctx=quant_ctx,
                norm_type="layernorm",
                mlp_type="gelu_fc",
                position_type=position_type,
                activation=activation,
                alibi_bias_scale=alibi_bias_scale,
                verbose=verbose,
                parallel_config=parallel,
            )

        return build_standard_decoder_engine(
            config,
            weights,
            max_cache_length,
            precision=precision,
            quant_ctx=quant_ctx,
            norm_type="layernorm",
            mlp_type="gelu_fc",
            position_type=position_type,
            activation=activation,
            alibi_bias_scale=alibi_bias_scale,
            verbose=verbose,
            debug_layer_outputs=debug_layer_outputs,
        )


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


def _runtime_config(model_dir: Path, config: ModelConfig, **updates) -> dict:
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
    """Build one Falcon bundle through family-owned code only."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("falcon does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("falcon does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("falcon does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("falcon does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("falcon does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task != "text_continuation":
        raise ValueError("falcon supports only task=text_continuation")

    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if not (
        str(config.model_type).lower().startswith("falcon")
        or str(config.model_type).lower() in {"refinedweb", "refinedwebmodel"}
    ):
        raise ValueError(f"Falcon does not support model_type={config.model_type!r}")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("Falcon precision must be fp32, fp16, or bf16")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 256),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("Falcon max_sequence_length exceeds checkpoint context capacity")
    if request.quantization not in {None, "none", "fp8"}:
        raise NotImplementedError(f"Falcon does not support quantization={request.quantization!r}")
    quantized = request.quantization == "fp8"
    if quantized and precision != "fp16":
        raise NotImplementedError("Falcon fp8 quantization requires precision fp16")
    if quantized and request.tensor_parallel_size != 1:
        raise NotImplementedError("Falcon fp8 quantization does not support tensor parallelism")
    if request.fp32_layers:
        raise NotImplementedError("Falcon does not expose mixed-precision layer selection")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("Falcon does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("falcon does not support max_prefill_tokens")

    parallel = ParallelConfig(
        tp_size=_positive_int(request.tensor_parallel_size, "tensor_parallel_size")
    )
    parallel.validate()
    model = _FalconModel()
    config.raw["_model_dir"] = str(model_dir)
    config.raw["_resolved_build_precision"] = precision
    config.raw["_parallel_build_enabled"] = parallel.enabled
    weights = model.load_weights(str(model_dir), config)
    quant_ctx = None
    if quantized:
        from . import graph_ops
        from .quantization import calibrate_falcon_fp8

        quant_ctx = calibrate_falcon_fp8(config, weights, graph_ops)

    writer.set_header(family="falcon", task=request.task, backend=request.backend)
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
        config.raw["_decoder_engine_role"] = "prefill"
        prefill = model.build_engine(
            config,
            weights,
            max_sequence_length,
            precision=precision,
            quant_ctx=quant_ctx,
            verbose=bool(request.verbose),
            debug_layer_outputs=False,
            parallel_config=parallel,
        )
        config.raw["_decoder_engine_role"] = "decode"
        decode = model.build_engine(
            config,
            weights,
            max_sequence_length,
            precision=precision,
            quant_ctx=quant_ctx,
            verbose=bool(request.verbose),
            debug_layer_outputs=False,
            parallel_config=parallel,
        )
        config.raw.pop("_decoder_engine_role", None)
        writer.add_bytes("engine.plan", decode)
        writer.add_bytes("prefill.plan", prefill)
        layout = "split"

    writer.add_json(
        "runtime.json",
        _runtime_config(
            model_dir,
            config,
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
