# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Marian family plugin -- encoder-decoder machine translation model.

Marian is an encoder-decoder transformer for machine translation:
  - Encoder: token embeddings + sinusoidal positional embeddings (static)
             -> N self-attention layers -> encoder output
  - Decoder: autoregressive text generation with causal self-attention (KV cache)
             + cross-attention to encoder output + Swish (SiLU) MLP
  - Uses LayerNorm (not RMSNorm), Swish activation
  - scale_embedding: True (multiply embeddings by sqrt(d_model))
  - normalize_before: False (post-LayerNorm, like BART)
  - No final layer norm (add_final_layer_norm: False)
  - Static positional embeddings (sinusoidal, stored as embed_positions.weight)
  - Shared encoder/decoder vocabulary; tied embeddings for lm_head
  - model_type: "marian", architectures: ["MarianMTModel"]
  - decoder_start_token_id = pad_token_id (62517 for opus-mt-en-ru)
  - eos_token_id = 0

Cross-attention design:
  The cross_k/cross_v inputs to the decoder engine are the RAW encoder output
  (same tensor copied to all layers). The per-layer K/V projections are baked
  into the decoder TRT graph. The C++ runtime copies the raw encoder output
  to all cross_k/cross_v slots.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tensorrt as trt

from .config import ModelConfig
from .checkpoint_mapper import (
    WeightDict,
    _open_torch_checkpoint,
    _load_tensor,
    _has_tensor,
    _transpose_2d,
)
from . import graph_ops
from .quantization import configure_fp8_build
from .parallel import ParallelConfig, normalize_parallel_config


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def _make_sinusoidal_pos_embed(n_pos: int, dim: int) -> np.ndarray:
    """Generate sinusoidal positional embeddings matching MarianSinusoidalPositionalEmbedding."""
    position_enc = np.array(
        [[pos / np.power(10000.0, 2 * (j // 2) / dim) for j in range(dim)] for pos in range(n_pos)],
        dtype=np.float64,
    )
    sentinel = dim // 2 if dim % 2 == 0 else (dim // 2) + 1
    out = np.empty((n_pos, dim), dtype=np.float32)
    out[:, 0:sentinel] = np.sin(position_enc[:, 0::2]).astype(np.float32)
    out[:, sentinel:] = np.cos(position_enc[:, 1::2]).astype(np.float32)
    return out


def _load_embed_tokens(readers, preferred_key: str) -> np.ndarray:
    """Load token embedding tensor, falling back to shared embedding keys."""
    for key in (preferred_key, "model.shared.weight", "shared.weight"):
        if _has_tensor(readers, key):
            return _load_tensor(readers, key).astype(np.float32)
    raise KeyError(
        f"Tensor not found: {preferred_key} (fallback keys 'model.shared.weight', 'shared.weight' also absent)"
    )


class _MarianModel:
    def ensure_tokenizer_json(
        self,
        model_dir: str | Path,
        *,
        previous_error: str | None = None,
    ) -> bool:
        from .tokenizer_json import ensure_tokenizer_json

        return ensure_tokenizer_json(model_dir, previous_error=previous_error)

    def load_weights(self, model_dir: str, config: ModelConfig) -> WeightDict:
        model_dir_path = Path(model_dir)
        readers = _open_torch_checkpoint(model_dir_path)
        raw = config.raw
        enc_layers = raw.get("encoder_layers", config.num_hidden_layers)
        dec_layers = raw.get("decoder_layers", config.num_hidden_layers)
        enc_heads = raw.get("encoder_attention_heads", config.num_attention_heads)
        dec_heads = raw.get("decoder_attention_heads", config.num_attention_heads)
        enc_ffn = raw.get("encoder_ffn_dim", config.intermediate_size)
        dec_ffn = raw.get("decoder_ffn_dim", config.intermediate_size)
        max_position_embeddings = raw.get("max_position_embeddings", 512)

        weights = WeightDict()
        weights["_enc_layers"] = enc_layers
        weights["_dec_layers"] = dec_layers
        weights["_enc_heads"] = enc_heads
        weights["_dec_heads"] = dec_heads
        weights["_enc_ffn"] = enc_ffn
        weights["_dec_ffn"] = dec_ffn
        weights["_max_position_embeddings"] = max_position_embeddings

        act_fn = str(raw.get("activation_function", getattr(config, "hidden_act", None) or "swish")).lower()
        weights["_activation_function"] = "silu" if act_fn == "swish" else act_fn

        enc_embed = _load_embed_tokens(readers, "model.encoder.embed_tokens.weight")
        weights["enc_embedding"] = enc_embed
        if _has_tensor(readers, "model.encoder.embed_positions.weight"):
            weights["enc_pos_embedding"] = _load_tensor(
                readers, "model.encoder.embed_positions.weight"
            ).astype(np.float32)
        else:
            weights["enc_pos_embedding"] = _make_sinusoidal_pos_embed(
                max_position_embeddings, config.hidden_size or enc_embed.shape[1]
            )

        for i in range(enc_layers):
            hf = f"model.encoder.layers.{i}"
            pfx = f"enc_layer.{i}"
            for proj in ("q", "k", "v"):
                weights[f"{pfx}.w_{proj}"] = _transpose_2d(
                    _load_tensor(readers, f"{hf}.self_attn.{proj}_proj.weight"), f"enc_{proj}"
                )
                weights[f"{pfx}.b_{proj}"] = _load_tensor(
                    readers, f"{hf}.self_attn.{proj}_proj.bias"
                ).astype(np.float32)
            weights[f"{pfx}.w_o"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.self_attn.out_proj.weight"), "enc_o"
            )
            weights[f"{pfx}.b_o"] = _load_tensor(readers, f"{hf}.self_attn.out_proj.bias").astype(
                np.float32
            )
            weights[f"{pfx}.attn_norm"] = _load_tensor(
                readers, f"{hf}.self_attn_layer_norm.weight"
            ).astype(np.float32)
            weights[f"{pfx}.attn_norm_beta"] = _load_tensor(
                readers, f"{hf}.self_attn_layer_norm.bias"
            ).astype(np.float32)
            weights[f"{pfx}.w_fc1"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.fc1.weight"), "enc_fc1"
            )
            weights[f"{pfx}.b_fc1"] = _load_tensor(readers, f"{hf}.fc1.bias").astype(np.float32)
            weights[f"{pfx}.w_fc2"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.fc2.weight"), "enc_fc2"
            )
            weights[f"{pfx}.b_fc2"] = _load_tensor(readers, f"{hf}.fc2.bias").astype(np.float32)
            weights[f"{pfx}.ffn_norm"] = _load_tensor(
                readers, f"{hf}.final_layer_norm.weight"
            ).astype(np.float32)
            weights[f"{pfx}.ffn_norm_beta"] = _load_tensor(
                readers, f"{hf}.final_layer_norm.bias"
            ).astype(np.float32)

        dec_embed = _load_embed_tokens(readers, "model.decoder.embed_tokens.weight")
        weights["dec_embedding"] = dec_embed
        if _has_tensor(readers, "model.decoder.embed_positions.weight"):
            weights["dec_pos_embedding"] = _load_tensor(
                readers, "model.decoder.embed_positions.weight"
            ).astype(np.float32)
        else:
            weights["dec_pos_embedding"] = _make_sinusoidal_pos_embed(
                max_position_embeddings, config.hidden_size or dec_embed.shape[1]
            )

        for i in range(dec_layers):
            hf = f"model.decoder.layers.{i}"
            pfx = f"layer.{i}"
            for proj in ("q", "k", "v"):
                weights[f"{pfx}.w_{proj}"] = _transpose_2d(
                    _load_tensor(readers, f"{hf}.self_attn.{proj}_proj.weight"), f"dec_{proj}"
                )
                weights[f"{pfx}.{proj}_bias"] = _load_tensor(
                    readers, f"{hf}.self_attn.{proj}_proj.bias"
                ).astype(np.float32)
            weights[f"{pfx}.w_o"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.self_attn.out_proj.weight"), "dec_o"
            )
            weights[f"{pfx}.o_bias"] = _load_tensor(
                readers, f"{hf}.self_attn.out_proj.bias"
            ).astype(np.float32)
            weights[f"{pfx}.input_norm"] = _load_tensor(
                readers, f"{hf}.self_attn_layer_norm.weight"
            ).astype(np.float32)
            weights[f"{pfx}.input_norm_beta"] = _load_tensor(
                readers, f"{hf}.self_attn_layer_norm.bias"
            ).astype(np.float32)
            for proj in ("q", "k", "v"):
                weights[f"{pfx}.cross_w_{proj}"] = _transpose_2d(
                    _load_tensor(readers, f"{hf}.encoder_attn.{proj}_proj.weight"), f"xattn_{proj}"
                )
                weights[f"{pfx}.cross_b_{proj}"] = _load_tensor(
                    readers, f"{hf}.encoder_attn.{proj}_proj.bias"
                ).astype(np.float32)
            weights[f"{pfx}.cross_w_o"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.encoder_attn.out_proj.weight"), "xattn_o"
            )
            weights[f"{pfx}.cross_b_o"] = _load_tensor(
                readers, f"{hf}.encoder_attn.out_proj.bias"
            ).astype(np.float32)
            weights[f"{pfx}.cross_attn_norm"] = _load_tensor(
                readers, f"{hf}.encoder_attn_layer_norm.weight"
            ).astype(np.float32)
            weights[f"{pfx}.cross_attn_norm_beta"] = _load_tensor(
                readers, f"{hf}.encoder_attn_layer_norm.bias"
            ).astype(np.float32)
            weights[f"{pfx}.w_fc1"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.fc1.weight"), "dec_fc1"
            )
            weights[f"{pfx}.fc1_bias"] = _load_tensor(readers, f"{hf}.fc1.bias").astype(np.float32)
            weights[f"{pfx}.w_fc2"] = _transpose_2d(
                _load_tensor(readers, f"{hf}.fc2.weight"), "dec_fc2"
            )
            weights[f"{pfx}.fc2_bias"] = _load_tensor(readers, f"{hf}.fc2.bias").astype(np.float32)
            weights[f"{pfx}.post_attn_norm"] = _load_tensor(
                readers, f"{hf}.final_layer_norm.weight"
            ).astype(np.float32)
            weights[f"{pfx}.post_attn_norm_beta"] = _load_tensor(
                readers, f"{hf}.final_layer_norm.bias"
            ).astype(np.float32)

        weights["w_out"] = _transpose_2d(dec_embed.copy(), "embedding_tied")

        if _has_tensor(readers, "final_logits_bias"):
            weights["final_logits_bias"] = (
                _load_tensor(readers, "final_logits_bias").astype(np.float32).flatten()
            )
        else:
            weights["final_logits_bias"] = np.zeros(config.vocab_size, dtype=np.float32)

        return weights

    def build_engine(
        self,
        config: ModelConfig,
        weights: WeightDict,
        max_cache_length: int,
        *,
        verbose: bool = False,
        debug_layer_outputs: bool = False,
        parallel_config=None,
        precision: str = "fp32",
        quant_ctx=None,
    ) -> bytes:
        parallel = normalize_parallel_config(parallel_config)
        if parallel.enabled:
            if quant_ctx is not None:
                raise NotImplementedError("Marian tensor-parallel decoder builds do not support FP8")
            if precision != "fp32":
                raise NotImplementedError(
                    "Marian tensor-parallel decoder builds currently require fp32"
                )
            parallel.validate()
            from .decoder_tp_builder import build_marian_tp_decoder_engine

            return build_marian_tp_decoder_engine(
                config,
                weights,
                max_cache_length,
                verbose=verbose,
                debug_layer_outputs=debug_layer_outputs,
                parallel_config=parallel,
            )

        dec_layers = weights["_dec_layers"]
        dec_heads = weights["_dec_heads"]
        dec_ffn = weights["_dec_ffn"]
        max_pos = weights["_max_position_embeddings"]
        hidden = config.hidden_size
        vocab = config.vocab_size
        head_dim = hidden // dec_heads
        attention_window = max_cache_length + 1
        max_enc_seq_len = max_pos
        if precision == "fp16":
            work_np_dtype, work_trt_dtype = np.float16, trt.float16
        elif precision == "fp32":
            work_np_dtype, work_trt_dtype = np.float32, trt.float32
        else:
            raise ValueError(f"Unsupported Marian precision: {precision}")

        logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        trt_config = builder.create_builder_config()
        trt_config.builder_optimization_level = 1
        trt_config.clear_flag(trt.BuilderFlag.TF32)
        configure_fp8_build(trt_config, quant_ctx)

        token_id = network.add_input("token_id", trt.int32, (1,))
        position_id = network.add_input("position_id", trt.int32, (1,))
        attention_mask = network.add_input("attention_mask", trt.float32, (attention_window,))

        cache_k_inputs, cache_v_inputs = [], []
        for i in range(dec_layers):
            cache_k_inputs.append(
                network.add_input(
                    graph_ops.layer_tensor_name("cache_k", i),
                    trt.float32,
                    (max_cache_length, hidden),
                )
            )
            cache_v_inputs.append(
                network.add_input(
                    graph_ops.layer_tensor_name("cache_v", i),
                    trt.float32,
                    (max_cache_length, hidden),
                )
            )

        cross_k_inputs, cross_v_inputs = [], []
        for i in range(dec_layers):
            cross_k_inputs.append(
                network.add_input(
                    graph_ops.layer_tensor_name("cross_k", i),
                    trt.float32,
                    (max_enc_seq_len, hidden),
                )
            )
            cross_v_inputs.append(
                network.add_input(
                    graph_ops.layer_tensor_name("cross_v", i),
                    trt.float32,
                    (max_enc_seq_len, hidden),
                )
            )

        encoder_mask = network.add_input("encoder_mask", trt.float32, (max_enc_seq_len,))

        embedding_table = graph_ops.add_constant(
            network, (vocab, hidden), weights["dec_embedding"], dtype=work_np_dtype
        )
        pos_embed_np = weights["dec_pos_embedding"]
        pos_embedding_table = graph_ops.add_constant(
            network, pos_embed_np.shape, pos_embed_np, dtype=work_np_dtype
        )

        token_embed = network.add_gather(embedding_table, token_id, 0).get_output(0)
        scale_val = np.sqrt(float(hidden))
        scale_const = graph_ops.add_constant(
            network, (1, 1), np.array([scale_val], dtype=work_np_dtype), dtype=work_np_dtype
        )
        token_embed = network.add_elementwise(
            token_embed, scale_const, trt.ElementWiseOperation.PROD
        ).get_output(0)
        pos_embed = network.add_gather(pos_embedding_table, position_id, 0).get_output(0)
        hidden_state = network.add_elementwise(
            token_embed, pos_embed, trt.ElementWiseOperation.SUM
        ).get_output(0)

        if debug_layer_outputs:
            _mark_debug_output(network, hidden_state, "debug_embed")

        cache_k_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in cache_k_inputs
        ]
        cache_v_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in cache_v_inputs
        ]
        cross_k_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in cross_k_inputs
        ]
        cross_v_work = [
            network.add_cast(value, work_trt_dtype).get_output(0)
            if value.dtype != work_trt_dtype
            else value
            for value in cross_v_inputs
        ]
        attention_mask_work = (
            network.add_cast(attention_mask, work_trt_dtype).get_output(0)
            if attention_mask.dtype != work_trt_dtype
            else attention_mask
        )
        encoder_mask_work = (
            network.add_cast(encoder_mask, work_trt_dtype).get_output(0)
            if encoder_mask.dtype != work_trt_dtype
            else encoder_mask
        )

        present_k_outputs, present_v_outputs = [], []
        for layer_idx in range(dec_layers):
            prefix = f"layer.{layer_idx}"
            result = _add_marian_decoder_layer(
                network=network,
                hidden=hidden_state,
                cache_k=cache_k_work[layer_idx],
                cache_v=cache_v_work[layer_idx],
                cross_k=cross_k_work[layer_idx],
                cross_v=cross_v_work[layer_idx],
                attention_mask=attention_mask_work,
                encoder_mask=encoder_mask_work,
                eps=config.rms_norm_eps,
                weights=weights,
                prefix=prefix,
                hidden_size=hidden,
                num_heads=dec_heads,
                head_dim=head_dim,
                ffn_dim=dec_ffn,
                max_cache_length=max_cache_length,
                max_enc_seq_len=max_enc_seq_len,
                dtype=work_np_dtype,
                quant_ctx=quant_ctx,
            )
            hidden_state = result["hidden"]
            present_k_outputs.append(result["present_k"])
            present_v_outputs.append(result["present_v"])
            if debug_layer_outputs:
                _mark_debug_output(network, hidden_state, f"debug_hidden_{layer_idx}")

        logits = graph_ops.add_matmul_rhs_constant(
            network, hidden_state, hidden, vocab, weights["w_out"], dtype=work_np_dtype
        )
        logits = graph_ops.add_bias_sum(
            network, logits, vocab, weights["final_logits_bias"], dtype=work_np_dtype
        )
        if logits.dtype != trt.float32:
            logits = network.add_cast(logits, trt.float32).get_output(0)
        logits.name = "logits"
        network.mark_output(logits)

        for i in range(dec_layers):
            present_k = present_k_outputs[i]
            present_v = present_v_outputs[i]
            if present_k.dtype != trt.float32:
                present_k = network.add_cast(present_k, trt.float32).get_output(0)
                present_v = network.add_cast(present_v, trt.float32).get_output(0)
            present_k.name = graph_ops.layer_tensor_name("present_k", i)
            present_v.name = graph_ops.layer_tensor_name("present_v", i)
            network.mark_output(present_k)
            network.mark_output(present_v)

        if verbose:
            print(
                f"[trtmc build] Building Marian decoder ({dec_layers}L, "
                f"h={hidden}, heads={dec_heads}, ffn={dec_ffn}, "
                f"cache={max_cache_length}, precision={precision})",
                file=sys.stderr,
            )
        plan = builder.build_serialized_network(network, trt_config)
        if plan is None:
            raise RuntimeError("TensorRT decoder engine build failed")
        return bytes(plan)

    def build_vision_engine(
        self,
        model_dir: str,
        config: ModelConfig,
        weights: WeightDict,
        *,
        verbose: bool = False,
        precision: str = "fp32",
        quant_ctx=None,
    ) -> bytes | None:
        return _build_marian_encoder(
            config, weights, verbose=verbose, precision=precision, quant_ctx=quant_ctx
        )

    def get_vl_config(self, config: ModelConfig) -> dict | None:
        raw = config.raw
        eos_id = raw.get("eos_token_id", 0)
        pad_id = raw.get("pad_token_id", 62517)
        decoder_start_token_id = raw.get("decoder_start_token_id", pad_id)
        return {
            "max_source_positions": raw.get("max_position_embeddings", 512),
            "encoder_layers": raw.get("encoder_layers", config.num_hidden_layers),
            "decoder_layers": raw.get("decoder_layers", config.num_hidden_layers),
            "encoder_ffn_dim": raw.get("encoder_ffn_dim", config.intermediate_size),
            "decoder_ffn_dim": raw.get("decoder_ffn_dim", config.intermediate_size),
            "encoder_attention_heads": raw.get(
                "encoder_attention_heads", config.num_attention_heads
            ),
            "decoder_attention_heads": raw.get(
                "decoder_attention_heads", config.num_attention_heads
            ),
            "has_vision_engine": True,
            "decoder_start_token_id": decoder_start_token_id,
            "eos_token_id": eos_id,
            "scale_embedding": raw.get("scale_embedding", True),
            "activation_function": raw.get("activation_function", "swish"),
        }


def _build_marian_encoder(config, weights, *, verbose=False, precision="fp32", quant_ctx=None):
    enc_layers = weights["_enc_layers"]
    enc_heads = weights["_enc_heads"]
    enc_ffn = weights["_enc_ffn"]
    max_pos = weights["_max_position_embeddings"]
    hidden = config.hidden_size
    vocab = config.vocab_size
    if precision == "fp16":
        work_np_dtype, work_trt_dtype = np.float16, trt.float16
    elif precision == "fp32":
        work_np_dtype, work_trt_dtype = np.float32, trt.float32
    else:
        raise ValueError(f"Unsupported Marian precision: {precision}")

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    tc = builder.create_builder_config()
    tc.builder_optimization_level = 1
    tc.clear_flag(trt.BuilderFlag.TF32)
    configure_fp8_build(tc, quant_ctx)

    input_ids = network.add_input("input_ids", trt.int32, (max_pos,))
    attention_mask = network.add_input("attention_mask", trt.float32, (max_pos,))

    embed_table = graph_ops.add_constant(
        network, (vocab, hidden), weights["enc_embedding"], dtype=work_np_dtype
    )
    pos_embed_np = weights["enc_pos_embedding"]

    token_embed = network.add_gather(embed_table, input_ids, 0).get_output(0)
    scale_val = np.sqrt(float(hidden))
    scale_const = graph_ops.add_constant(
        network, (1, 1), np.array([scale_val], dtype=work_np_dtype), dtype=work_np_dtype
    )
    token_embed = network.add_elementwise(
        token_embed, scale_const, trt.ElementWiseOperation.PROD
    ).get_output(0)

    # Position embeddings cover full sequence; add as constant (no Gather needed)
    pos_embed = graph_ops.add_constant(
        network, (max_pos, hidden), pos_embed_np, dtype=work_np_dtype
    )

    hs = network.add_elementwise(token_embed, pos_embed, trt.ElementWiseOperation.SUM).get_output(0)

    # Reshape attention mask [max_pos] -> [1, 1, 1, max_pos]
    # for native IAttention broadcast across heads and query positions.
    enc_mask_4d = network.add_shuffle(attention_mask)
    enc_mask_4d.reshape_dims = (1, 1, 1, max_pos)
    enc_mask = enc_mask_4d.get_output(0)
    if enc_mask.dtype != work_trt_dtype:
        enc_mask = network.add_cast(enc_mask, work_trt_dtype).get_output(0)

    for li in range(enc_layers):
        pfx = f"enc_layer.{li}"
        head_dim = hidden // enc_heads

        q = graph_ops.add_bias_sum(
            network,
            _project(
                network, hs, hidden, hidden, weights, f"{pfx}.w_q", work_np_dtype, quant_ctx
            ),
            hidden,
            weights[f"{pfx}.b_q"],
            dtype=work_np_dtype,
        )
        k = graph_ops.add_bias_sum(
            network,
            _project(
                network, hs, hidden, hidden, weights, f"{pfx}.w_k", work_np_dtype, quant_ctx
            ),
            hidden,
            weights[f"{pfx}.b_k"],
            dtype=work_np_dtype,
        )
        v = graph_ops.add_bias_sum(
            network,
            _project(
                network, hs, hidden, hidden, weights, f"{pfx}.w_v", work_np_dtype, quant_ctx
            ),
            hidden,
            weights[f"{pfx}.b_v"],
            dtype=work_np_dtype,
        )

        ctx_flat = graph_ops.add_attention_from_rows(
            network,
            q,
            k,
            v,
            num_heads=enc_heads,
            head_dim=head_dim,
            q_seq=max_pos,
            kv_seq=max_pos,
            mask=enc_mask,
        )

        out_proj = graph_ops.add_bias_sum(
            network,
            _project(
                network, ctx_flat, hidden, hidden, weights, f"{pfx}.w_o", work_np_dtype, quant_ctx
            ),
            hidden,
            weights[f"{pfx}.b_o"],
            dtype=work_np_dtype,
        )

        hs = network.add_elementwise(hs, out_proj, trt.ElementWiseOperation.SUM).get_output(0)
        hs = graph_ops.add_layer_norm_native(
            network,
            hs,
            hidden,
            weights[f"{pfx}.attn_norm"],
            weights[f"{pfx}.attn_norm_beta"],
            config.rms_norm_eps,
            dtype=work_np_dtype,
        )

        fc1 = graph_ops.add_bias_sum(
            network,
            _project(
                network, hs, hidden, enc_ffn, weights, f"{pfx}.w_fc1", work_np_dtype, quant_ctx
            ),
            enc_ffn,
            weights[f"{pfx}.b_fc1"],
            dtype=work_np_dtype,
        )
        act_fn = weights.get("_activation_function", "silu")
        act = graph_ops.add_activation(network, fc1, act_fn, dtype=work_np_dtype)
        fc2 = graph_ops.add_bias_sum(
            network,
            _project(
                network, act, enc_ffn, hidden, weights, f"{pfx}.w_fc2", work_np_dtype, quant_ctx
            ),
            hidden,
            weights[f"{pfx}.b_fc2"],
            dtype=work_np_dtype,
        )

        hs = network.add_elementwise(hs, fc2, trt.ElementWiseOperation.SUM).get_output(0)
        hs = graph_ops.add_layer_norm_native(
            network,
            hs,
            hidden,
            weights[f"{pfx}.ffn_norm"],
            weights[f"{pfx}.ffn_norm_beta"],
            config.rms_norm_eps,
            dtype=work_np_dtype,
        )

    if hs.dtype != trt.float32:
        hs = network.add_cast(hs, trt.float32).get_output(0)
    hs.name = "encoder_output"
    network.mark_output(hs)

    if verbose:
        print(
            f"[trtmc build] Building Marian encoder ({enc_layers}L, "
            f"h={hidden}, heads={enc_heads}, precision={precision})",
            file=sys.stderr,
        )
    plan = builder.build_serialized_network(network, tc)
    if plan is None:
        raise RuntimeError("TensorRT encoder engine build failed")
    return bytes(plan)


def _project(network, lhs, lhs_width, rhs_width, weights, name, dtype, quant_ctx):
    """Projection ``lhs @ weights[name]``; FP8 Q/DQ when ``quant_ctx`` quantizes ``name``."""
    if quant_ctx is None:
        return graph_ops.add_matmul_rhs_constant(
            network, lhs, lhs_width, rhs_width, weights[name], dtype=dtype
        )
    return quant_ctx.maybe_quantized_matmul(
        network, lhs, lhs_width, rhs_width, weights[name], name, dtype=dtype
    )


def _add_marian_decoder_layer(
    *,
    network,
    hidden,
    cache_k,
    cache_v,
    cross_k,
    cross_v,
    attention_mask,
    encoder_mask,
    eps,
    weights,
    prefix,
    hidden_size,
    num_heads,
    head_dim,
    ffn_dim,
    max_cache_length,
    max_enc_seq_len,
    dtype=np.float32,
    quant_ctx=None,
):
    attention_size = hidden_size
    attention_window = max_cache_length + 1

    q = graph_ops.add_bias_sum(
        network,
        _project(
            network, hidden, hidden_size, attention_size, weights, f"{prefix}.w_q", dtype, quant_ctx
        ),
        attention_size,
        weights[f"{prefix}.q_bias"],
        dtype=dtype,
    )
    k = graph_ops.add_bias_sum(
        network,
        _project(
            network, hidden, hidden_size, attention_size, weights, f"{prefix}.w_k", dtype, quant_ctx
        ),
        attention_size,
        weights[f"{prefix}.k_bias"],
        dtype=dtype,
    )
    v = graph_ops.add_bias_sum(
        network,
        _project(
            network, hidden, hidden_size, attention_size, weights, f"{prefix}.w_v", dtype, quant_ctx
        ),
        attention_size,
        weights[f"{prefix}.v_bias"],
        dtype=dtype,
    )
    present_k, present_v = k, v

    kr = network.add_shuffle(k)
    kr.reshape_dims = (1, attention_size)
    vr = network.add_shuffle(v)
    vr.reshape_dims = (1, attention_size)
    ak = network.add_concatenation([cache_k, kr.get_output(0)])
    ak.axis = 0
    av = network.add_concatenation([cache_v, vr.get_output(0)])
    av.axis = 0

    m4 = network.add_shuffle(attention_mask)
    m4.reshape_dims = (1, 1, 1, attention_window)
    cf = graph_ops.add_attention_from_rows(
        network,
        q,
        ak.get_output(0),
        av.get_output(0),
        num_heads=num_heads,
        head_dim=head_dim,
        q_seq=1,
        kv_seq=attention_window,
        mask=m4.get_output(0),
    )
    sa = graph_ops.add_bias_sum(
        network,
        _project(
            network, cf, attention_size, hidden_size, weights, f"{prefix}.w_o", dtype, quant_ctx
        ),
        hidden_size,
        weights[f"{prefix}.o_bias"],
        dtype=dtype,
    )

    psa = network.add_elementwise(hidden, sa, trt.ElementWiseOperation.SUM).get_output(0)
    psa = graph_ops.add_layer_norm_native(
        network,
        psa,
        hidden_size,
        weights[f"{prefix}.input_norm"],
        weights[f"{prefix}.input_norm_beta"],
        eps,
        dtype=dtype,
    )

    cq = graph_ops.add_bias_sum(
        network,
        _project(
            network,
            psa,
            hidden_size,
            attention_size,
            weights,
            f"{prefix}.cross_w_q",
            dtype,
            quant_ctx,
        ),
        attention_size,
        weights[f"{prefix}.cross_b_q"],
        dtype=dtype,
    )
    ck_proj = graph_ops.add_bias_sum(
        network,
        _project(
            network,
            cross_k,
            hidden_size,
            attention_size,
            weights,
            f"{prefix}.cross_w_k",
            dtype,
            quant_ctx,
        ),
        attention_size,
        weights[f"{prefix}.cross_b_k"],
        dtype=dtype,
    )
    cv_proj = graph_ops.add_bias_sum(
        network,
        _project(
            network,
            cross_v,
            hidden_size,
            attention_size,
            weights,
            f"{prefix}.cross_w_v",
            dtype,
            quant_ctx,
        ),
        attention_size,
        weights[f"{prefix}.cross_b_v"],
        dtype=dtype,
    )

    enc_mask_4d = network.add_shuffle(encoder_mask)
    enc_mask_4d.reshape_dims = (1, 1, 1, max_enc_seq_len)
    ccf = graph_ops.add_attention_from_rows(
        network,
        cq,
        ck_proj,
        cv_proj,
        num_heads=num_heads,
        head_dim=head_dim,
        q_seq=1,
        kv_seq=max_enc_seq_len,
        mask=enc_mask_4d.get_output(0),
    )
    ca = graph_ops.add_bias_sum(
        network,
        _project(
            network,
            ccf,
            attention_size,
            hidden_size,
            weights,
            f"{prefix}.cross_w_o",
            dtype,
            quant_ctx,
        ),
        hidden_size,
        weights[f"{prefix}.cross_b_o"],
        dtype=dtype,
    )

    pca = network.add_elementwise(psa, ca, trt.ElementWiseOperation.SUM).get_output(0)
    pca = graph_ops.add_layer_norm_native(
        network,
        pca,
        hidden_size,
        weights[f"{prefix}.cross_attn_norm"],
        weights[f"{prefix}.cross_attn_norm_beta"],
        eps,
        dtype=dtype,
    )

    fc1 = graph_ops.add_bias_sum(
        network,
        _project(
            network, pca, hidden_size, ffn_dim, weights, f"{prefix}.w_fc1", dtype, quant_ctx
        ),
        ffn_dim,
        weights[f"{prefix}.fc1_bias"],
        dtype=dtype,
    )
    act_fn = weights.get("_activation_function", "silu")
    act = graph_ops.add_activation(network, fc1, act_fn, dtype=dtype)
    fc2 = graph_ops.add_bias_sum(
        network,
        _project(
            network, act, ffn_dim, hidden_size, weights, f"{prefix}.w_fc2", dtype, quant_ctx
        ),
        hidden_size,
        weights[f"{prefix}.fc2_bias"],
        dtype=dtype,
    )

    out = network.add_elementwise(pca, fc2, trt.ElementWiseOperation.SUM).get_output(0)
    out = graph_ops.add_layer_norm_native(
        network,
        out,
        hidden_size,
        weights[f"{prefix}.post_attn_norm"],
        weights[f"{prefix}.post_attn_norm_beta"],
        eps,
        dtype=dtype,
    )

    return {"hidden": out, "present_k": present_k, "present_v": present_v}


def _mark_debug_output(network, tensor, name):
    out = tensor
    if out.dtype != trt.float32:
        out = network.add_cast(out, trt.float32).get_output(0)
    out.name = name
    network.mark_output(out)


_BUNDLE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.model",
    "source.spm",
    "spiece.model",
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


def _runtime_config(model_dir: Path, config: ModelConfig, model: _MarianModel, **updates) -> dict:
    runtime = {
        "vocab_size": config.vocab_size,
        "hidden_size": config.hidden_size,
        "bos_token_id": config.bos_token_id,
        "eos_token_id": config.eos_token_id,
        "pad_token_id": config.pad_token_id,
    }
    runtime.update(model.get_vl_config(config) or {})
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
    """Build one Marian encoder-decoder bundle through family-owned code."""
    if request.dynamic_kv_cache:
        raise NotImplementedError("marian does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("marian does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("marian does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("marian does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("marian does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task != "conditional_text_generation":
        raise ValueError("marian supports only task=conditional_text_generation")
    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if str(config.model_type).lower() != "marian":
        raise ValueError(f"Marian does not support model_type={config.model_type!r}")
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16"}:
        raise ValueError("Marian precision must be fp32 or fp16")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 256),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("Marian max_sequence_length exceeds checkpoint context capacity")
    quantization = str(request.quantization or "none").lower()
    if quantization not in {"none", "fp8"}:
        raise NotImplementedError(
            f"Marian supports quantization 'fp8' or none; got quantization={request.quantization!r}"
        )
    if quantization == "fp8" and config.raw.get("quantization_config"):
        raise ValueError(
            "the checkpoint is already quantized; FP8 self-quantization needs the original checkpoint"
        )
    if request.fp32_layers:
        raise NotImplementedError("Marian does not support mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("Marian does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("marian does not support max_prefill_tokens")
    parallel = ParallelConfig(
        tp_size=_positive_int(request.tensor_parallel_size, "tensor_parallel_size")
    )
    parallel.validate()
    if parallel.enabled and precision != "fp32":
        raise NotImplementedError("Marian tensor-parallel builds require fp32")
    if parallel.enabled and quantization == "fp8":
        raise NotImplementedError("Marian tensor-parallel builds do not support FP8")
    model = _MarianModel()
    config.raw["_model_dir"] = str(model_dir)
    with tempfile.TemporaryDirectory(prefix="trtmc-marian-tokenizer-") as temporary:
        tokenizer_dir = Path(temporary)
        for filename in _BUNDLE_FILES:
            source = model_dir / filename
            if source.is_file():
                shutil.copyfile(source, tokenizer_dir / filename)
        if not (tokenizer_dir / "tokenizer.json").is_file():
            model.ensure_tokenizer_json(tokenizer_dir)
        if not (tokenizer_dir / "tokenizer.json").is_file():
            raise FileNotFoundError("Marian checkpoint cannot produce tokenizer.json")
        tokenizer_files = {
            filename: (tokenizer_dir / filename).read_bytes()
            for filename in _BUNDLE_FILES
            if (tokenizer_dir / filename).is_file()
        }
    weights = model.load_weights(str(model_dir), config)
    quant_ctx = None
    if quantization == "fp8":
        from .quantization import calibrate_marian_fp8

        quant_ctx = calibrate_marian_fp8(config, weights, graph_ops)
    writer.set_header(family="marian", task=request.task, backend=request.backend)
    if parallel.enabled:
        for rank in range(parallel.tp_size):
            plan = model.build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                verbose=bool(request.verbose),
                debug_layer_outputs=False,
                parallel_config=parallel.for_rank(rank),
            )
            writer.add_bytes(f"engine.rank{rank}.plan", plan)
    else:
        plan = model.build_engine(
            config,
            weights,
            max_sequence_length,
            precision=precision,
            verbose=bool(request.verbose),
            debug_layer_outputs=False,
            parallel_config=parallel,
            quant_ctx=quant_ctx,
        )
        writer.add_bytes("engine.plan", plan)
    encoder_plan = model.build_vision_engine(
        str(model_dir),
        config,
        weights,
        precision=precision,
        verbose=bool(request.verbose),
        quant_ctx=quant_ctx,
    )
    if encoder_plan is None:
        raise RuntimeError("Marian encoder build returned no engine")
    writer.add_bytes("encoder.plan", encoder_plan)
    writer.add_json(
        "runtime.json",
        _runtime_config(
            model_dir,
            config,
            model,
            precision=precision,
            max_cache_length=max_sequence_length,
            decoder_engine_layout="single",
            tensor_parallel_size=parallel.tp_size,
            tensor_parallel_mode="tensor_parallel" if parallel.enabled else "single",
        ),
    )
    for filename, data in tokenizer_files.items():
        writer.add_bytes(filename, data)
