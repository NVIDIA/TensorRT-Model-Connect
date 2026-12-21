# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Eagle VLM family plugin — embedding and reranking models.

Supports NVIDIA Llama-Nemotron embed-vl-1b-v2 and rerank-vl-1b-v2:
  - Text backbone: Llama 3.2 1B (16 layers, 2048 hidden, GQA 32/8)
  - Vision encoder: SigLIP-2 (27 layers, 1152 hidden, 16 heads)
  - Embedding mode: encode text/image -> mean pool -> L2 normalize -> float vector
  - Reranking mode: cross-encode query+doc -> relevance score

Detection:
  - model_type starts with "llama_nemotron_vl"
  - Architectures: LlamaNemotronVLModel, LlamaNemotronVLForSequenceClassification
  - Reranker detected from: model_type contains "rerank", or
    architectures contain "SequenceClassification"

Weight prefix: language_model.* (not model.layers.*)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import sys

import numpy as np

from .config import ModelConfig
from .parallel import ParallelConfig
from .checkpoint_mapper import (
    WeightDict,
    _open_safetensors,
    _load_tensor,
    _has_tensor,
    _transpose_2d,
)
from .parallel import normalize_parallel_config
from .quantization import calibrate_eagle, configure_fp8_build, is_quantized_checkpoint

if TYPE_CHECKING:
    pass


_RERANKER_MAX_BATCH_SIZE = 2


def _is_reranker(config: ModelConfig) -> bool:
    """Detect reranking mode from config."""
    if config.raw.get("is_reranker", False):
        return True
    mt = config.model_type.lower()
    if "rerank" in mt:
        return True
    archs = config.raw.get("architectures", [])
    for arch in archs:
        if "rerank" in arch.lower() or "sequenceclassification" in arch.lower():
            return True
    return False


def _resolve_rope_scaling(config: ModelConfig) -> dict:
    """Return the checkpoint RoPE scaling contract across HF schema versions."""
    raw = config.raw
    llm_config = raw.get("llm_config")
    sources = (llm_config, raw) if isinstance(llm_config, dict) else (raw,)
    for source in sources:
        for key in ("rope_parameters", "rope_scaling"):
            value = source.get(key)
            if isinstance(value, dict):
                return value
    return {}


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _EagleModel:
    def load_weights(
        self,
        model_dir: str,
        config: ModelConfig,
        *,
        quant_ctx=None,
    ) -> WeightDict:
        return _load_eagle_weights(model_dir, config, quant_ctx=quant_ctx)

    def build_engine(
        self,
        config: ModelConfig,
        weights: WeightDict,
        max_cache_length: int,
        *,
        precision: str = "fp32",
        quant_ctx=None,
        verbose: bool = False,
        parallel_config=None,
        single_forward: bool = False,
    ) -> bytes:
        is_rerank = _is_reranker(config)
        parallel = normalize_parallel_config(parallel_config)
        if parallel.enabled:
            if single_forward:
                raise ValueError("Eagle single forward pass requires one GPU")
            parallel.validate()
            from .tp_builder import build_eagle_vlm_tp_engine

            return build_eagle_vlm_tp_engine(
                config,
                weights,
                max_cache_length,
                is_reranker=is_rerank,
                precision=precision,
                verbose=verbose,
                parallel_config=parallel,
            )
        return _build_eagle_engine(
            config,
            weights,
            max_cache_length,
            is_reranker=is_rerank,
            precision=precision,
            quant_ctx=quant_ctx,
            verbose=verbose,
            single_forward=single_forward,
        )

    def build_vision_engine(
        self,
        model_dir: str,
        config: ModelConfig,
        weights: WeightDict,
        *,
        precision: str = "fp32",
        verbose: bool = False,
        single_forward: bool = False,
    ) -> bytes | None:
        # The reranking runtime accepts only query/document tokens and the
        # text engine exposes no image inputs. Do not build or package an
        # unreachable vision engine for this mode.
        if _is_reranker(config) and not single_forward:
            return None
        if single_forward and (
            config.raw.get("select_layer", -1) != -1
            or config.raw.get("downsample_ratio", 0.5) != 0.5
        ):
            raise ValueError("Eagle single forward pass requires final vision features and 2x2 merging")
        vision_config = config.raw.get("vision_config")
        if vision_config is None:
            return None
        vision_weights = _load_vision_weights(model_dir, config)
        return _build_siglip_vision_engine(
            vision_config,
            vision_weights,
            precision=precision,
            verbose=verbose,
            single_forward=single_forward,
        )

    def get_vl_config(self, config: ModelConfig) -> dict | None:
        """Return embedding/reranking config for the bundle."""
        is_rerank = _is_reranker(config)
        vc = config.raw.get("vision_config", {})
        image_size = vc.get("image_size", 384)
        patch_size = vc.get("patch_size", 14)

        # After 2x2 pixel_shuffle merge, the num_vision_tokens is reduced by 4
        merge_size = 2
        num_merged = (image_size // patch_size // merge_size) ** 2

        cfg = {
            "is_reranker": is_rerank,
            "embedding_dim": config.hidden_size,
            "vision_image_size": image_size,
            "vision_patch_size": patch_size,
            "num_vision_tokens": num_merged,
            "vision_output_dim": config.hidden_size,  # MLP projector output = text hidden
            "preprocessor_type": "simple_chw",
        }
        return cfg


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------


def _load_eagle_weights(model_dir: str, config: ModelConfig, *, quant_ctx=None) -> WeightDict:
    """Load Eagle text backbone weights (Llama architecture).

    Projections owned by ``quant_ctx`` are not loaded: the engine consumes the checkpoint's
    FP8 bytes, so the decoder keeps a shape-only placeholder.
    """
    from pathlib import Path

    model_dir_path = Path(model_dir)
    readers = _open_safetensors(model_dir_path)

    hidden = config.hidden_size
    vocab = config.vocab_size
    num_layers = config.num_hidden_layers
    num_kv_heads = config.num_key_value_heads
    kv_attention_size = num_kv_heads * config.head_dim

    weights = WeightDict()

    # Embedding — detect prefix
    embed_key = "language_model.embed_tokens.weight"
    if not _has_tensor(readers, embed_key):
        embed_key = "model.language_model.embed_tokens.weight"
    if not _has_tensor(readers, embed_key):
        embed_key = "language_model.model.embed_tokens.weight"
    if not _has_tensor(readers, embed_key):
        embed_key = "model.embed_tokens.weight"
    embedding = _load_tensor(readers, embed_key)
    assert embedding.shape == (vocab, hidden), (
        f"Embedding shape {embedding.shape} != ({vocab}, {hidden})"
    )
    weights["embedding"] = embedding.astype(np.float32)

    # Detect layer prefix
    if _has_tensor(readers, "language_model.layers.0.input_layernorm.weight"):
        layer_prefix = "language_model.layers"
    elif _has_tensor(readers, "model.language_model.layers.0.input_layernorm.weight"):
        layer_prefix = "model.language_model.layers"
    elif _has_tensor(readers, "language_model.model.layers.0.input_layernorm.weight"):
        layer_prefix = "language_model.model.layers"
    elif _has_tensor(readers, "model.layers.0.input_layernorm.weight"):
        layer_prefix = "model.layers"
    else:
        raise RuntimeError("Cannot find text decoder layer weights")

    attention_size = 0
    mlp_size = 0

    def _projection(prefix: str, hf_prefix: str, engine_key: str, hf_stem: str) -> np.ndarray:
        """One projection as [in, out], or a shape-only placeholder when it is quantized."""
        name = f"{prefix}.{engine_key}"
        if quant_ctx is not None and quant_ctx.should_quantize(name):
            w = quant_ctx.scales[name].weight
            return np.broadcast_to(np.zeros((), dtype=np.float32), (w.in_features, w.out_features))
        if quant_ctx is not None and name in quant_ctx.dense_weights:
            raw = quant_ctx.dense_weights[name]
        else:
            raw = _load_tensor(readers, f"{hf_prefix}.{hf_stem}.weight")
        return _transpose_2d(raw, hf_stem.rsplit(".", 1)[-1])

    for layer_idx in range(num_layers):
        prefix = f"layer.{layer_idx}"
        hf_prefix = f"{layer_prefix}.{layer_idx}"

        # Norms
        input_norm = _load_tensor(readers, f"{hf_prefix}.input_layernorm.weight")
        post_norm = _load_tensor(readers, f"{hf_prefix}.post_attention_layernorm.weight")
        weights[f"{prefix}.input_norm"] = input_norm.astype(np.float32)
        weights[f"{prefix}.post_attn_norm"] = post_norm.astype(np.float32)

        # Q/K/V/O projections
        q_t = _projection(prefix, hf_prefix, "w_q", "self_attn.q_proj")
        k_t = _projection(prefix, hf_prefix, "w_k", "self_attn.k_proj")
        v_t = _projection(prefix, hf_prefix, "w_v", "self_attn.v_proj")
        o_t = _projection(prefix, hf_prefix, "w_o", "self_attn.o_proj")

        if attention_size == 0:
            attention_size = q_t.shape[1]

        weights[f"{prefix}.w_q"] = q_t
        weights[f"{prefix}.w_k"] = k_t
        weights[f"{prefix}.w_v"] = v_t
        weights[f"{prefix}.w_o"] = o_t

        # SwiGLU MLP
        gate_t = _projection(prefix, hf_prefix, "w_gate", "mlp.gate_proj")
        up_t = _projection(prefix, hf_prefix, "w_up", "mlp.up_proj")
        down_t = _projection(prefix, hf_prefix, "w_down", "mlp.down_proj")

        if mlp_size == 0:
            mlp_size = gate_t.shape[1]

        weights[f"{prefix}.w_gate"] = gate_t
        weights[f"{prefix}.w_up"] = up_t
        weights[f"{prefix}.w_down"] = down_t

    # Final norm — derive from layer_prefix
    final_norm_key = f"{layer_prefix.rsplit('.layers', 1)[0]}.norm.weight"
    if not _has_tensor(readers, final_norm_key):
        final_norm_key = "language_model.model.norm.weight"
    if not _has_tensor(readers, final_norm_key):
        final_norm_key = "model.norm.weight"
    if _has_tensor(readers, final_norm_key):
        weights["final_norm"] = _load_tensor(readers, final_norm_key).astype(np.float32)

    # Pooling head / score head (if present)
    # Eagle embedding uses the last hidden state with mean pooling + L2 norm
    # Eagle reranking uses a score head: linear projection from hidden -> 1
    for key_name in (
        "score.weight",
        "model.score.weight",
        "classifier.weight",
        "language_model.score.weight",
    ):
        if _has_tensor(readers, key_name):
            score_w = _load_tensor(readers, key_name)
            weights["score_weight"] = _transpose_2d(score_w, "score")
            break

    for key_name in (
        "score.bias",
        "model.score.bias",
        "classifier.bias",
        "language_model.score.bias",
    ):
        if _has_tensor(readers, key_name):
            weights["score_bias"] = _load_tensor(readers, key_name).astype(np.float32)
            break

    # No LM head needed for embedding/reranking (no token generation)
    # But we need w_out as a placeholder for the standard builder check
    weights["w_out"] = np.zeros((hidden, 1), dtype=np.float32)

    weights["_attention_size"] = attention_size
    weights["_kv_attention_size"] = kv_attention_size
    weights["_mlp_size"] = mlp_size

    return weights


def _load_vision_weights(model_dir: str, config: ModelConfig) -> WeightDict:
    """Load SigLIP-2 vision encoder weights."""
    from pathlib import Path

    model_dir_path = Path(model_dir)
    readers = _open_safetensors(model_dir_path)

    weights = WeightDict()
    for reader in readers:
        for key in reader.keys():
            if key.startswith("vision_model.") or key.startswith("visual."):
                weights[key] = _load_tensor(readers, key)
            elif key.startswith("model.vision_model."):
                # Rerank model uses model.vision_model.* prefix — strip model.
                canon = key[len("model.") :]
                weights[canon] = _load_tensor(readers, key)
            elif key.startswith("vision_tower."):
                canon = key.replace("vision_tower.", "vision_model.")
                weights[canon] = _load_tensor(readers, key)
            elif key.startswith("multi_modal_projector."):
                weights[key] = _load_tensor(readers, key)
            elif key.startswith("mlp1.") or key.startswith("model.mlp1."):
                canon = key.replace("model.", "", 1) if key.startswith("model.mlp1.") else key
                weights[canon] = _load_tensor(readers, key)

    return weights


# ---------------------------------------------------------------------------
# TRT engine builders
# ---------------------------------------------------------------------------


def _build_eagle_engine(
    config: ModelConfig,
    weights: WeightDict,
    max_cache_length: int,
    *,
    is_reranker: bool = False,
    precision: str = "fp32",
    quant_ctx=None,
    verbose: bool = False,
    single_forward: bool = False,
) -> bytes:
    """Build Eagle text backbone engine for embedding or reranking.

    For embedding: output is [1, hidden] (last hidden state at position 0,
    to be mean-pooled and L2-normalized in C++).

    For reranking: output is [1, 1] relevance score (via score head).

    Unlike the standard decoder, this is a SINGLE forward pass encoder
    (no autoregressive loop, no KV cache).
    """
    import tensorrt as trt
    from . import graph_ops
    from . import graph_blocks

    if precision == "fp16":
        work_np_dtype, work_trt_dtype = np.float16, trt.float16
    elif precision == "fp32":
        work_np_dtype, work_trt_dtype = np.float32, trt.float32
    else:
        raise ValueError(f"Unsupported Eagle VLM precision {precision!r}; expected fp32 or fp16")

    if single_forward and config.raw.get("pooling", "avg") != "avg":
        raise ValueError("Eagle single forward pass requires average pooling")

    attention_size: int = weights.get("_attention_size", config.attention_size)
    mlp_size: int = weights.get("_mlp_size", config.intermediate_size)
    hidden = config.hidden_size
    vocab = config.vocab_size
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    head_dim = attention_size // num_heads
    kv_attention_size = graph_blocks.infer_kv_attention_size(
        weights, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    seq_length = max_cache_length  # max sequence length for the encoder
    if seq_length < 1:
        raise ValueError("Eagle VLM max_cache_length must be positive")

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    trt_config = builder.create_builder_config()
    trt_config.builder_optimization_level = 1
    if single_forward and precision == "fp32":
        trt_config.clear_flag(trt.BuilderFlag.TF32)
    configure_fp8_build(trt_config, quant_ctx)

    # --- Inputs ---
    # Text reranking has no public image-input path. Give it a dynamic token
    # dimension so short query/document pairs do not execute the full cache
    # capacity. Embedding keeps the static multimodal input contract.
    if is_reranker:
        input_ids = network.add_input("input_ids", trt.int32, (-1, -1))
        attention_mask_input = network.add_input("attention_mask", trt.int32, (-1, -1))
        profile = builder.create_optimization_profile()
        opt_seq = min(128, seq_length)
        profile.set_shape(
            "input_ids",
            (1, 1),
            (_RERANKER_MAX_BATCH_SIZE, opt_seq),
            (_RERANKER_MAX_BATCH_SIZE, seq_length),
        )
        profile.set_shape(
            "attention_mask",
            (1, 1),
            (_RERANKER_MAX_BATCH_SIZE, opt_seq),
            (_RERANKER_MAX_BATCH_SIZE, seq_length),
        )
        input_shape = network.add_shape(input_ids).get_output(0)
        sequence_slice = network.add_slice(input_shape, start=(1,), shape=(1,), stride=(1,))
        sequence_shape = sequence_slice.get_output(0)
        runtime_sequence_length = None
    else:
        input_ids = network.add_input("input_ids", trt.int32, (seq_length,))
        # attention_mask: 1 for real tokens, 0 for padding.
        attention_mask_input = network.add_input("attention_mask", trt.int32, (seq_length,))
        # Pre-computed features and selector for image-token positions.
        input_embed = network.add_input("input_embed", trt.float32, (seq_length, hidden))
        use_input_embed = network.add_input("use_input_embed", trt.float32, (seq_length,))
        if work_trt_dtype != trt.float32:
            input_embed = network.add_cast(input_embed, work_trt_dtype).get_output(0)
            use_input_embed = network.add_cast(use_input_embed, work_trt_dtype).get_output(0)
        runtime_sequence_length = seq_length

    if is_reranker and single_forward:
        input_embed = network.add_input("input_embed", trt.float32, (-1, -1, hidden))
        use_input_embed = network.add_input("use_input_embed", trt.float32, (-1, -1))
        profile.set_shape(
            "input_embed", (1, 1, hidden),
            (_RERANKER_MAX_BATCH_SIZE, opt_seq, hidden),
            (_RERANKER_MAX_BATCH_SIZE, seq_length, hidden),
        )
        profile.set_shape(
            "use_input_embed", (1, 1),
            (_RERANKER_MAX_BATCH_SIZE, opt_seq),
            (_RERANKER_MAX_BATCH_SIZE, seq_length),
        )
        if work_trt_dtype != trt.float32:
            input_embed = network.add_cast(input_embed, work_trt_dtype).get_output(0)
            use_input_embed = network.add_cast(use_input_embed, work_trt_dtype).get_output(0)
    if is_reranker:
        trt_config.add_optimization_profile(profile)

    # --- Embedding with input_embed bypass ---
    embedding_table = graph_ops.add_constant(
        network, (vocab, hidden), weights["embedding"], dtype=work_np_dtype
    )
    # Gather: [seq_length] -> [seq_length, hidden]
    gather = network.add_gather(embedding_table, input_ids, 0)
    token_embed = gather.get_output(0)

    if is_reranker and not single_forward:
        hidden_state = token_embed
    else:
        # Select image features only at positions marked by use_input_embed.
        use_reshape = network.add_shuffle(use_input_embed)
        use_reshape.reshape_dims = (0, 0, 1) if is_reranker else (seq_length, 1)
        ones_bcast = graph_ops.add_constant(
            network, (1,) * (3 if is_reranker else 2),
            np.array([1.0], dtype=work_np_dtype), dtype=work_np_dtype,
        )
        inv_use = network.add_elementwise(
            ones_bcast, use_reshape.get_output(0), trt.ElementWiseOperation.SUB
        )
        embed_part = network.add_elementwise(
            input_embed, use_reshape.get_output(0), trt.ElementWiseOperation.PROD
        )
        token_part = network.add_elementwise(
            token_embed, inv_use.get_output(0), trt.ElementWiseOperation.PROD
        )
        merged = network.add_elementwise(
            embed_part.get_output(0), token_part.get_output(0), trt.ElementWiseOperation.SUM
        )
        hidden_state = merged.get_output(0)

    # Preserve the reranker's residual stream, norms, attention, and Q/K/V
    # outputs in FP32. Matrix-heavy projections stay in the requested
    # precision. The final four MLP down projections return to FP32 to protect
    # the score ordering closest to the output head.
    stable_reranker_residual = is_reranker and work_np_dtype != np.float32
    if stable_reranker_residual and hidden_state.dtype != trt.float32:
        hidden_state = network.add_cast(hidden_state, trt.float32).get_output(0)

    # --- RoPE tables ---
    graph_ops.validate_native_rope_dim(head_dim, field_name="head_dim")
    # Hugging Face 5.x calls this rope_parameters, while the pinned Nemotron
    # checkpoint still publishes llm_config.rope_scaling.
    rope_params = _resolve_rope_scaling(config)
    rope_type = rope_params.get("rope_type") or rope_params.get("type", "")
    if rope_type == "llama3":
        cos_half_np = _make_llama3_rope_table_half_dim(
            seq_length,
            head_dim,
            config.rope_theta,
            True,
            factor=rope_params.get("factor", 1.0),
            low_freq_factor=rope_params.get("low_freq_factor", 1.0),
            high_freq_factor=rope_params.get("high_freq_factor", 1.0),
            original_max_position_embeddings=rope_params.get(
                "original_max_position_embeddings", 8192
            ),
        )
        sin_half_np = _make_llama3_rope_table_half_dim(
            seq_length,
            head_dim,
            config.rope_theta,
            False,
            factor=rope_params.get("factor", 1.0),
            low_freq_factor=rope_params.get("low_freq_factor", 1.0),
            high_freq_factor=rope_params.get("high_freq_factor", 1.0),
            original_max_position_embeddings=rope_params.get(
                "original_max_position_embeddings", 8192
            ),
        )
    else:
        cos_half_np = graph_ops.make_rope_table_half_dim(
            seq_length, head_dim, config.rope_theta, True
        )
        sin_half_np = graph_ops.make_rope_table_half_dim(
            seq_length, head_dim, config.rope_theta, False
        )
    cos_half_tensor = graph_ops.add_constant(
        network, cos_half_np.shape, cos_half_np, dtype=work_np_dtype
    )
    sin_half_tensor = graph_ops.add_constant(
        network, sin_half_np.shape, sin_half_np, dtype=work_np_dtype
    )
    stable_cos_half_tensor = cos_half_tensor
    stable_sin_half_tensor = sin_half_tensor
    if stable_reranker_residual:
        stable_cos_half_tensor = graph_ops.add_constant(
            network, cos_half_np.shape, cos_half_np, dtype=np.float32
        )
        stable_sin_half_tensor = graph_ops.add_constant(
            network, sin_half_np.shape, sin_half_np, dtype=np.float32
        )
    all_rope_position_ids = graph_ops.add_constant(
        network, (seq_length,), np.arange(seq_length, dtype=np.int32), dtype=np.int32
    )
    if is_reranker:
        position_slice = network.add_slice(
            all_rope_position_ids, start=(0,), shape=(1,), stride=(1,)
        )
        position_slice.set_input(2, sequence_shape)
        position_row = network.add_shuffle(position_slice.get_output(0))
        position_row.reshape_dims = (1, -1)
        zero_ids = network.add_elementwise(input_ids, input_ids, trt.ElementWiseOperation.SUB)
        batched_positions = network.add_elementwise(
            zero_ids.get_output(0), position_row.get_output(0), trt.ElementWiseOperation.SUM
        )
        rope_position_ids = batched_positions.get_output(0)
    else:
        rope_position_ids = all_rope_position_ids
    norm_scalar_shape = (1, 1, 1) if is_reranker else (1, 1)
    norm_np_dtype = np.float32 if stable_reranker_residual else work_np_dtype
    eps_tensor = graph_ops.add_constant(
        network,
        norm_scalar_shape,
        np.array([config.rms_norm_eps], dtype=norm_np_dtype),
        dtype=norm_np_dtype,
    )
    attn_scale = 1.0 / np.sqrt(max(head_dim, 1))

    # --- Build padding attention mask from attention_mask input ---
    # attention_mask is [seq_length] with 1=real, 0=padding.
    # We need a [1, seq_length, seq_length] additive mask where
    # positions attending TO padding get -1e10.
    # Convert int32 mask to float: 0 -> -1e10, 1 -> 0.0
    mask_float = network.add_cast(attention_mask_input, work_trt_dtype)
    # (1 - mask) * -1e10: padding positions get -1e10
    mask_scalar_shape = (1, 1) if is_reranker else (1,)
    ones_const = graph_ops.add_constant(
        network, mask_scalar_shape, np.array([1.0], dtype=work_np_dtype), dtype=work_np_dtype
    )
    mask_penalty = -1e4 if precision == "fp16" else -1e10
    neg_large = graph_ops.add_constant(
        network,
        mask_scalar_shape,
        np.array([mask_penalty], dtype=work_np_dtype),
        dtype=work_np_dtype,
    )
    inv_mask = network.add_elementwise(
        ones_const, mask_float.get_output(0), trt.ElementWiseOperation.SUB
    )  # [seq_length]: 0 for real, 1 for pad
    pad_penalty = network.add_elementwise(
        inv_mask.get_output(0), neg_large, trt.ElementWiseOperation.PROD
    )  # [seq_length]: 0.0 for real, -1e10 for pad
    if is_reranker:
        # [1, 1, 1, S] broadcasts across query positions without materializing
        # an S-by-S mask.
        dynamic_mask = network.add_shuffle(pad_penalty.get_output(0))
        dynamic_mask.reshape_dims = (0, 1, 1, -1)
        pad_mask_4d = dynamic_mask.get_output(0)
    else:
        pad_mask_row = network.add_shuffle(pad_penalty.get_output(0))
        pad_mask_row.reshape_dims = (1, seq_length)
        query_zeros = graph_ops.add_constant(
            network,
            (seq_length, 1),
            np.zeros((seq_length, 1), dtype=work_np_dtype),
            dtype=work_np_dtype,
        )
        pad_mask_2d = network.add_elementwise(
            query_zeros, pad_mask_row.get_output(0), trt.ElementWiseOperation.SUM
        )
        pad_mask_4d = graph_ops.add_2d_mask_to_4d(network, pad_mask_2d.get_output(0))
    # --- Encoder layers (no KV cache -- full self-attention over seq_length) ---
    # Single-pass encoder: process all positions at once.
    # Eagle uses LlamaBidirectionalModel with is_causal=False, so we use
    # bidirectional (non-causal) attention -- no upper-triangular mask.
    # The padding mask prevents real tokens from attending to padding positions.
    # Output: hidden_states [seq_length, hidden_size]

    for layer_idx in range(num_layers):
        prefix = f"layer.{layer_idx}"

        def _projection(lhs, in_width, out_width, key, *, fp32_compute=False, prefix=prefix):
            """One layer projection: FP8 Q/DQ when quantized, the constant matmul otherwise."""
            name = f"{prefix}.{key}"
            if quant_ctx is not None and quant_ctx.should_quantize(name):
                out = quant_ctx.maybe_quantized_matmul(
                    network, lhs, in_width, out_width, None, name, dtype=work_np_dtype
                )
                if fp32_compute and out.dtype != trt.float32:
                    # The reranker keeps Q/K/V in fp32 (its RoPE tables are fp32).
                    out = network.add_cast(out, trt.float32).get_output(0)
                return out
            return graph_ops.add_matmul_rhs_constant(
                network,
                lhs,
                in_width,
                out_width,
                weights[name],
                dtype=work_np_dtype,
                fp32_compute=fp32_compute,
            )

        # Pre-norm
        norm1 = graph_blocks.apply_norm(
            network,
            hidden_state,
            hidden,
            weights[f"{prefix}.input_norm"],
            None,
            eps_tensor,
            "rmsnorm",
            dtype=norm_np_dtype,
        )
        compute_norm1 = norm1
        if stable_reranker_residual and compute_norm1.dtype != work_trt_dtype:
            compute_norm1 = network.add_cast(compute_norm1, work_trt_dtype).get_output(0)

        # Self-attention: Q, K, V projections
        q = _projection(
            compute_norm1,
            hidden,
            attention_size,
            "w_q",
            fp32_compute=stable_reranker_residual,
        )
        k = _projection(
            compute_norm1,
            hidden,
            kv_attention_size,
            "w_k",
            fp32_compute=stable_reranker_residual,
        )
        v = _projection(
            compute_norm1,
            hidden,
            kv_attention_size,
            "w_v",
            fp32_compute=stable_reranker_residual,
        )

        q_rope = graph_ops.add_apply_rope_native(
            network,
            q,
            num_heads,
            head_dim,
            stable_cos_half_tensor,
            stable_sin_half_tensor,
            rope_position_ids,
            head_dim,
            sequence_length=runtime_sequence_length,
        )
        k_rope = graph_ops.add_apply_rope_native(
            network,
            k,
            num_kv_heads,
            head_dim,
            stable_cos_half_tensor,
            stable_sin_half_tensor,
            rope_position_ids,
            head_dim,
            sequence_length=runtime_sequence_length,
        )

        attn_concat = graph_ops.add_attention_from_rows(
            network,
            q_rope,
            k_rope,
            v,
            num_heads=num_heads,
            head_dim=head_dim,
            num_kv_heads=num_kv_heads,
            q_seq=runtime_sequence_length,
            kv_seq=runtime_sequence_length,
            mask=pad_mask_4d,
            scale=attn_scale,
            fp32_accumulation=stable_reranker_residual,
        )

        # Output projection
        compute_attn_concat = attn_concat
        if stable_reranker_residual and compute_attn_concat.dtype != work_trt_dtype:
            compute_attn_concat = network.add_cast(compute_attn_concat, work_trt_dtype).get_output(
                0
            )
        proj_out = _projection(compute_attn_concat, attention_size, hidden, "w_o")
        if stable_reranker_residual and proj_out.dtype != trt.float32:
            proj_out = network.add_cast(proj_out, trt.float32).get_output(0)

        # Residual
        residual1 = network.add_elementwise(hidden_state, proj_out, trt.ElementWiseOperation.SUM)

        # Post-attention norm + MLP
        norm2 = graph_blocks.apply_norm(
            network,
            residual1.get_output(0),
            hidden,
            weights[f"{prefix}.post_attn_norm"],
            None,
            eps_tensor,
            "rmsnorm",
            dtype=norm_np_dtype,
        )
        compute_norm2 = norm2
        if stable_reranker_residual and compute_norm2.dtype != work_trt_dtype:
            compute_norm2 = network.add_cast(compute_norm2, work_trt_dtype).get_output(0)
        mlp_out = graph_blocks.add_swiglu_mlp(
            network,
            compute_norm2,
            weights=weights,
            prefix=prefix,
            hidden_size=hidden,
            mlp_size=mlp_size,
            dtype=work_np_dtype,
            fp32_down_projection=(stable_reranker_residual and layer_idx >= max(0, num_layers - 4)),
            quant_ctx=quant_ctx,
        )
        if stable_reranker_residual and mlp_out.dtype != trt.float32:
            mlp_out = network.add_cast(mlp_out, trt.float32).get_output(0)

        # Final residual
        residual2 = network.add_elementwise(
            residual1.get_output(0), mlp_out, trt.ElementWiseOperation.SUM
        )
        hidden_state = residual2.get_output(0)

    # --- Final norm ---
    final_norm = weights.get("final_norm")
    if final_norm is not None and len(final_norm) > 0:
        hidden_state = graph_blocks.apply_norm(
            network,
            hidden_state,
            hidden,
            final_norm,
            None,
            eps_tensor,
            "rmsnorm",
            dtype=norm_np_dtype,
        )

    # --- Output ---
    if is_reranker and "score_weight" in weights:
        # The pinned CrossEncoderHead is explicitly FP32 and casts the final
        # hidden states before applying its linear projection. Pool first, as
        # the checkpoint does, rather than averaging independently rounded
        # per-token logits in the runtime.
        score_input = hidden_state
        if score_input.dtype != trt.float32:
            score_input = network.add_cast(score_input, trt.float32).get_output(0)
        if config.raw["pooling"] == "avg":
            score_mask = network.add_cast(attention_mask_input, trt.float32).get_output(0)
            score_mask_3d = network.add_shuffle(score_mask)
            score_mask_3d.reshape_dims = (0, 0, 1)
            masked_hidden = network.add_elementwise(
                score_input, score_mask_3d.get_output(0), trt.ElementWiseOperation.PROD
            )
            hidden_sum = network.add_reduce(
                masked_hidden.get_output(0), trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
            )
            token_count = network.add_reduce(
                score_mask_3d.get_output(0), trt.ReduceOperation.SUM, 1 << 1, keep_dims=True
            )
            score_input = network.add_elementwise(
                hidden_sum.get_output(0), token_count.get_output(0), trt.ElementWiseOperation.DIV
            ).get_output(0)
        score = graph_ops.add_matmul_rhs_constant(
            network,
            score_input,
            hidden,
            weights["score_weight"].shape[1],
            weights["score_weight"],
            dtype=np.float32,
        )
        if "score_bias" in weights:
            score = graph_ops.add_bias_sum(
                network,
                score,
                weights["score_weight"].shape[1],
                weights["score_bias"],
                dtype=np.float32,
            )
        if score.dtype != trt.float32:
            score = network.add_cast(score, trt.float32).get_output(0)
        if single_forward:
            temperature = float(config.raw.get("temperature", 1.0))
            divisor = graph_ops.add_constant(
                network, (1, 1, 1), np.array([temperature], dtype=np.float32)
            )
            score = network.add_elementwise(
                score, divisor, trt.ElementWiseOperation.DIV
            ).get_output(0)
        score.name = "score"
        network.mark_output(score)
    else:
        # Embedding: output all hidden states [seq_length, hidden]
        # C++ will do mean pooling + L2 normalization
        output = hidden_state
        if output.dtype != trt.float32:
            output = network.add_cast(output, trt.float32).get_output(0)
        if single_forward:
            mask = network.add_cast(attention_mask_input, trt.float32).get_output(0)
            mask_col = network.add_shuffle(mask)
            mask_col.reshape_dims = (seq_length, 1)
            masked = network.add_elementwise(
                output, mask_col.get_output(0), trt.ElementWiseOperation.PROD
            ).get_output(0)
            total = network.add_reduce(masked, trt.ReduceOperation.SUM, 1, True).get_output(0)
            count = network.add_reduce(
                mask_col.get_output(0), trt.ReduceOperation.SUM, 1, True
            ).get_output(0)
            pooled = network.add_elementwise(total, count, trt.ElementWiseOperation.DIV).get_output(0)
            square = network.add_elementwise(pooled, pooled, trt.ElementWiseOperation.PROD).get_output(0)
            norm_squared = network.add_reduce(square, trt.ReduceOperation.SUM, 2, True).get_output(0)
            norm = network.add_unary(norm_squared, trt.UnaryOperation.SQRT).get_output(0)
            epsilon = graph_ops.add_constant(network, (1, 1), np.array([1e-12], dtype=np.float32))
            norm = network.add_elementwise(norm, epsilon, trt.ElementWiseOperation.MAX).get_output(0)
            output = network.add_elementwise(pooled, norm, trt.ElementWiseOperation.DIV).get_output(0)
        output.name = "hidden_states"
        network.mark_output(output)

    # --- Build ---
    mode_str = "reranking" if is_reranker else "embedding"
    if verbose:
        print(
            f"[trtmc build] Building Eagle {mode_str} engine "
            f"({num_layers} layers, hidden={hidden}, "
            f"attn={attention_size}, mlp={mlp_size}, "
            f"seq_len={seq_length}) ...",
            file=sys.stderr,
        )

    plan = builder.build_serialized_network(network, trt_config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")

    return bytes(plan)


def _build_siglip_vision_engine(
    vision_config: dict,
    weights: WeightDict,
    *,
    precision: str = "fp32",
    verbose: bool = False,
    single_forward: bool = False,
) -> bytes:
    """Build SigLIP-2 vision encoder TRT engine.

    Input: pixel_values [3, H, W]
    Output: vision_features [num_patches, vision_hidden_size]
    """
    import tensorrt as trt
    from . import graph_ops

    if single_forward:
        for key in ("mlp1.0.weight", "mlp1.1.weight", "mlp1.3.weight"):
            if key not in weights:
                raise ValueError(f"Missing Eagle vision projector weight: {key}")

    if precision == "fp16":
        work_np_dtype, work_trt_dtype = np.float16, trt.float16
    elif precision == "fp32":
        work_np_dtype, work_trt_dtype = np.float32, trt.float32
    else:
        raise ValueError(f"Unsupported Eagle VLM precision {precision!r}; expected fp32 or fp16")

    image_size = vision_config.get("image_size", 384)
    patch_size = vision_config.get("patch_size", 14)
    vision_hidden = vision_config.get("hidden_size", 1152)
    num_vision_layers = vision_config.get("num_hidden_layers", 27)
    num_vision_heads = vision_config.get("num_attention_heads", 16)
    layer_norm_eps = vision_config.get("layer_norm_eps", 1e-6)

    num_patches_h = image_size // patch_size
    num_patches_w = image_size // patch_size
    num_patches = num_patches_h * num_patches_w
    head_dim = vision_hidden // num_vision_heads

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    trt_config = builder.create_builder_config()
    trt_config.builder_optimization_level = 1
    if single_forward and precision == "fp32":
        trt_config.clear_flag(trt.BuilderFlag.TF32)

    # Input: pixel_values [3, image_size, image_size]
    pixel_values = network.add_input("pixel_values", trt.float32, (3, image_size, image_size))
    if work_trt_dtype != trt.float32:
        pixel_values = network.add_cast(pixel_values, work_trt_dtype).get_output(0)

    # --- Patch embedding (Conv2D) ---
    patch_proj_key = None
    for prefix in (
        "vision_model.vision_model.embeddings.patch_embedding.weight",
        "vision_model.embeddings.patch_embedding.weight",
        "visual.patch_embed.proj.weight",
    ):
        if prefix in weights:
            patch_proj_key = prefix
            break

    if patch_proj_key is not None:
        patch_w = weights[patch_proj_key]
        # Conv2D weight shape: [out_channels, in_channels, kH, kW]
        if patch_w.ndim == 4:
            patch_w_flat = patch_w.astype(work_np_dtype)
        else:
            patch_w_flat = patch_w.reshape(vision_hidden, 3, patch_size, patch_size).astype(
                work_np_dtype
            )

        # Reshape input for Conv2D: [1, 3, H, W]
        input_4d = network.add_shuffle(pixel_values)
        input_4d.reshape_dims = (1, 3, image_size, image_size)

        conv = network.add_convolution_nd(
            input_4d.get_output(0),
            vision_hidden,
            (patch_size, patch_size),
            trt.Weights(np.ascontiguousarray(patch_w_flat)),
        )
        conv.stride_nd = (patch_size, patch_size)

        # Look for bias (TRT conv expects rank-1 or rank-4 bias)
        for bias_key in (
            "vision_model.vision_model.embeddings.patch_embedding.bias",
            "vision_model.embeddings.patch_embedding.bias",
            "visual.patch_embed.proj.bias",
        ):
            if bias_key in weights:
                bias_data = weights[bias_key].astype(work_np_dtype).reshape(1, vision_hidden, 1, 1)
                conv.set_input(
                    2,
                    graph_ops.add_constant(
                        network, (1, vision_hidden, 1, 1), bias_data, dtype=work_np_dtype
                    ),
                )
                break

        # Conv output: [1, vision_hidden, num_patches_h, num_patches_w]
        # Reshape to [num_patches, vision_hidden]
        flatten = network.add_shuffle(conv.get_output(0))
        flatten.reshape_dims = (vision_hidden, num_patches)
        flatten.second_transpose = (1, 0)  # [num_patches, vision_hidden]
        hidden_state = flatten.get_output(0)
    else:
        # Alternate: identity (should not happen with valid weights)
        raise RuntimeError("Missing patch embedding weights for SigLIP-2")

    # --- Position embedding (if present) ---
    for pos_key in (
        "vision_model.vision_model.embeddings.position_embedding.weight",
        "vision_model.embeddings.position_embedding.weight",
        "visual.pos_embed",
    ):
        if pos_key in weights:
            pos_w = weights[pos_key].astype(work_np_dtype)
            if pos_w.shape[0] >= num_patches:
                pos_w = pos_w[:num_patches, :]
            pos_const = graph_ops.add_constant(
                network, (num_patches, vision_hidden), pos_w, dtype=work_np_dtype
            )
            pos_add = network.add_elementwise(hidden_state, pos_const, trt.ElementWiseOperation.SUM)
            hidden_state = pos_add.get_output(0)
            break

    eps_const = graph_ops.add_constant(
        network, (1, 1), np.array([layer_norm_eps], dtype=np.float32)
    )

    # --- Transformer layers ---
    for layer_idx in range(num_vision_layers):
        # Find layer prefix
        lp = None
        for prefix in (
            f"vision_model.vision_model.encoder.layers.{layer_idx}",
            f"vision_model.encoder.layers.{layer_idx}",
            f"visual.blocks.{layer_idx}",
        ):
            # Check if any weight starts with this prefix
            test_key = f"{prefix}.layer_norm1.weight"
            alt_key = f"{prefix}.norm1.weight"
            if test_key in weights or alt_key in weights:
                lp = prefix
                break

        if lp is None:
            raise ValueError(f"Missing SigLIP vision layer {layer_idx}")

        # Layer norm 1
        ln1_w_key = f"{lp}.layer_norm1.weight"
        if ln1_w_key not in weights:
            ln1_w_key = f"{lp}.norm1.weight"
        ln1_b_key = f"{lp}.layer_norm1.bias"
        if ln1_b_key not in weights:
            ln1_b_key = f"{lp}.norm1.bias"

        ln1_w = weights.get(ln1_w_key)
        ln1_b = weights.get(ln1_b_key)
        if ln1_w is not None:
            normed = _add_layer_norm_vision(
                network,
                hidden_state,
                vision_hidden,
                ln1_w.astype(np.float32),
                ln1_b.astype(np.float32)
                if ln1_b is not None
                else np.zeros(vision_hidden, dtype=np.float32),
                eps_const,
                dtype=work_np_dtype,
            )
        else:
            normed = hidden_state

        # Self-attention (simplified: fused QKV or separate Q/K/V)
        qkv_key = f"{lp}.self_attn.qkv.weight"
        if qkv_key not in weights:
            qkv_key = f"{lp}.attn.qkv.weight"

        if qkv_key in weights:
            # Fused QKV
            qkv_w = weights[qkv_key].astype(work_np_dtype)
            if qkv_w.shape[0] == 3 * vision_hidden:
                qkv_w_t = np.ascontiguousarray(qkv_w.T)
                qkv = graph_ops.add_matmul_rhs_constant(
                    network, normed, vision_hidden, 3 * vision_hidden, qkv_w_t, dtype=work_np_dtype
                )
            else:
                qkv = graph_ops.add_matmul_rhs_constant(
                    network,
                    normed,
                    vision_hidden,
                    3 * vision_hidden,
                    np.ascontiguousarray(qkv_w.T),
                    dtype=work_np_dtype,
                )

            # Split Q, K, V
            q_slice = network.add_slice(qkv, (0, 0), (num_patches, vision_hidden), (1, 1))
            k_slice = network.add_slice(
                qkv, (0, vision_hidden), (num_patches, vision_hidden), (1, 1)
            )
            v_slice = network.add_slice(
                qkv, (0, 2 * vision_hidden), (num_patches, vision_hidden), (1, 1)
            )
            q_out = q_slice.get_output(0)
            k_out = k_slice.get_output(0)
            v_out = v_slice.get_output(0)
        else:
            # Separate Q, K, V
            q_key = f"{lp}.self_attn.q_proj.weight"
            if q_key not in weights:
                q_key = f"{lp}.attn.q_proj.weight"
            k_key = f"{lp}.self_attn.k_proj.weight"
            if k_key not in weights:
                k_key = f"{lp}.attn.k_proj.weight"
            v_key = f"{lp}.self_attn.v_proj.weight"
            if v_key not in weights:
                v_key = f"{lp}.attn.v_proj.weight"

            q_w = weights[q_key].astype(work_np_dtype)
            k_w = weights[k_key].astype(work_np_dtype)
            v_w = weights[v_key].astype(work_np_dtype)

            q_out = graph_ops.add_matmul_rhs_constant(
                network,
                normed,
                vision_hidden,
                vision_hidden,
                np.ascontiguousarray(q_w.T),
                dtype=work_np_dtype,
            )
            k_out = graph_ops.add_matmul_rhs_constant(
                network,
                normed,
                vision_hidden,
                vision_hidden,
                np.ascontiguousarray(k_w.T),
                dtype=work_np_dtype,
            )
            v_out = graph_ops.add_matmul_rhs_constant(
                network,
                normed,
                vision_hidden,
                vision_hidden,
                np.ascontiguousarray(v_w.T),
                dtype=work_np_dtype,
            )

        # SigLIP attention projections have learned biases.
        if qkv_key in weights:
            bias = weights.get(qkv_key.replace("weight", "bias"))
            biases = [None] * 3 if bias is None else np.split(bias, 3)
        else:
            biases = [weights.get(key.replace("weight", "bias")) for key in (q_key, k_key, v_key)]
        projections = [q_out, k_out, v_out]
        for index, bias in enumerate(biases):
            if bias is not None:
                projections[index] = graph_ops.add_bias_sum(
                    network, projections[index], vision_hidden,
                    bias.astype(work_np_dtype), dtype=work_np_dtype,
                )
        q_out, k_out, v_out = projections
        concat = graph_ops.add_attention_from_rows(
            network,
            q_out,
            k_out,
            v_out,
            num_heads=num_vision_heads,
            head_dim=head_dim,
            q_seq=num_patches,
            kv_seq=num_patches,
        )

        # Output projection
        out_key = f"{lp}.self_attn.out_proj.weight"
        if out_key not in weights:
            out_key = f"{lp}.attn.out_proj.weight"
            if out_key not in weights:
                out_key = f"{lp}.attn.proj.weight"

        if out_key in weights:
            out_w = weights[out_key].astype(work_np_dtype)
            proj = graph_ops.add_matmul_rhs_constant(
                network,
                concat,
                vision_hidden,
                vision_hidden,
                np.ascontiguousarray(out_w.T),
                dtype=work_np_dtype,
            )
        else:
            proj = concat
        out_bias = weights.get(out_key.replace("weight", "bias"))
        if out_bias is not None:
            proj = graph_ops.add_bias_sum(
                network, proj, vision_hidden, out_bias.astype(work_np_dtype), dtype=work_np_dtype
            )

        # Residual
        res1 = network.add_elementwise(hidden_state, proj, trt.ElementWiseOperation.SUM)

        # Layer norm 2
        ln2_w_key = f"{lp}.layer_norm2.weight"
        if ln2_w_key not in weights:
            ln2_w_key = f"{lp}.norm2.weight"
        ln2_b_key = f"{lp}.layer_norm2.bias"
        if ln2_b_key not in weights:
            ln2_b_key = f"{lp}.norm2.bias"

        ln2_w = weights.get(ln2_w_key)
        ln2_b = weights.get(ln2_b_key)
        if ln2_w is not None:
            normed2 = _add_layer_norm_vision(
                network,
                res1.get_output(0),
                vision_hidden,
                ln2_w.astype(np.float32),
                ln2_b.astype(np.float32)
                if ln2_b is not None
                else np.zeros(vision_hidden, dtype=np.float32),
                eps_const,
                dtype=work_np_dtype,
            )
        else:
            normed2 = res1.get_output(0)

        # MLP: fc1 -> GELU -> fc2
        fc1_key = f"{lp}.mlp.fc1.weight"
        if fc1_key not in weights:
            fc1_key = f"{lp}.mlp.fc1.weight"
        fc2_key = f"{lp}.mlp.fc2.weight"
        if fc2_key not in weights:
            fc2_key = f"{lp}.mlp.fc2.weight"

        if fc1_key in weights and fc2_key in weights:
            fc1_w = weights[fc1_key].astype(work_np_dtype)
            fc2_w = weights[fc2_key].astype(work_np_dtype)

            mlp_hidden = fc1_w.shape[0]
            fc1_out = graph_ops.add_matmul_rhs_constant(
                network,
                normed2,
                vision_hidden,
                mlp_hidden,
                np.ascontiguousarray(fc1_w.T),
                dtype=work_np_dtype,
            )

            # GELU activation
            fc1_b_key = f"{lp}.mlp.fc1.bias"
            if fc1_b_key in weights:
                fc1_out = graph_ops.add_bias_sum(
                    network,
                    fc1_out,
                    mlp_hidden,
                    weights[fc1_b_key].astype(work_np_dtype),
                    dtype=work_np_dtype,
                )

            activation = (
                trt.ActivationType.GELU_TANH
                if vision_config.get("hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh"
                else trt.ActivationType.GELU_ERF
            )
            gelu_layer = network.add_activation(fc1_out, activation)

            fc2_out = graph_ops.add_matmul_rhs_constant(
                network,
                gelu_layer.get_output(0),
                mlp_hidden,
                vision_hidden,
                np.ascontiguousarray(fc2_w.T),
                dtype=work_np_dtype,
            )

            fc2_b_key = f"{lp}.mlp.fc2.bias"
            if fc2_b_key in weights:
                fc2_out = graph_ops.add_bias_sum(
                    network,
                    fc2_out,
                    vision_hidden,
                    weights[fc2_b_key].astype(work_np_dtype),
                    dtype=work_np_dtype,
                )
        else:
            fc2_out = normed2

        # Residual
        res2 = network.add_elementwise(res1.get_output(0), fc2_out, trt.ElementWiseOperation.SUM)
        hidden_state = res2.get_output(0)

    # SigLIP's last_hidden_state includes the final post-layer normalization.
    for prefix in ("vision_model.vision_model", "vision_model"):
        if f"{prefix}.post_layernorm.weight" in weights:
            hidden_state = _add_layer_norm_vision(
                network, hidden_state, vision_hidden,
                weights[f"{prefix}.post_layernorm.weight"].astype(np.float32),
                weights[f"{prefix}.post_layernorm.bias"].astype(np.float32),
                eps_const, dtype=work_np_dtype,
            )
            break

    # --- Pixel shuffle (2x2 merge) + MLP projector (mlp1) ---
    # Eagle VLM merges 2x2 adjacent patches before the MLP projector:
    # [num_patches, vision_hidden] -> [num_patches/4, 4*vision_hidden] -> MLP -> [num_patches/4, text_hidden]
    mlp1_ln_w = weights.get("mlp1.0.weight")
    mlp1_fc1_w = weights.get("mlp1.1.weight")
    mlp1_fc2_w = weights.get("mlp1.3.weight")

    if mlp1_ln_w is not None and mlp1_fc1_w is not None and mlp1_fc2_w is not None:
        mlp1_ln_b = weights.get("mlp1.0.bias")
        mlp1_fc1_b = weights.get("mlp1.1.bias")
        mlp1_fc2_b = weights.get("mlp1.3.bias")

        text_hidden_size = mlp1_fc2_w.shape[0]  # output dim of projector
        mlp1_in_dim = mlp1_ln_w.shape[0]  # typically 4*vision_hidden (4608 = 4*1152)
        merge_factor = mlp1_in_dim // vision_hidden  # e.g. 4 for 2x2 merge

        if merge_factor > 1:
            # Pixel shuffle: reshape [H*W, C] -> [H, W, C] -> [H//m, m, W//m, m, C] -> [H//m * W//m, m*m*C]
            m = int(np.sqrt(merge_factor))  # merge_size per spatial dim
            # Truncate spatial dims to be divisible by m
            h_trunc = (num_patches_h // m) * m
            w_trunc = (num_patches_w // m) * m
            out_h = num_patches_h // m
            out_w = num_patches_w // m
            num_merged = out_h * out_w

            # Reshape: [num_patches, vision_hidden] -> [num_patches_h, num_patches_w, vision_hidden]
            reshape_hw = network.add_shuffle(hidden_state)
            reshape_hw.reshape_dims = (num_patches_h, num_patches_w, vision_hidden)

            # Slice to truncated size if needed (discard edge patches)
            if h_trunc != num_patches_h or w_trunc != num_patches_w:
                slice_layer = network.add_slice(
                    reshape_hw.get_output(0),
                    (0, 0, 0),
                    (h_trunc, w_trunc, vision_hidden),
                    (1, 1, 1),
                )
                truncated = slice_layer.get_output(0)
            else:
                truncated = reshape_hw.get_output(0)

            # Reshape: [h_trunc, w_trunc, C] -> [out_h, m, out_w, m, C]
            reshape_merge = network.add_shuffle(truncated)
            reshape_merge.reshape_dims = (out_h, m, out_w, m, vision_hidden)
            # Transpose to [out_h, out_w, m, m, C]
            reshape_merge.second_transpose = (0, 2, 1, 3, 4)

            # Flatten: [out_h, out_w, m, m, C] -> [out_h*out_w, m*m*C]
            flatten = network.add_shuffle(reshape_merge.get_output(0))
            flatten.reshape_dims = (num_merged, mlp1_in_dim)
            hidden_state = flatten.get_output(0)

            if verbose:
                print(
                    f"[trtmc build] Pixel shuffle: [{num_patches_h}x{num_patches_w}, {vision_hidden}] -> "
                    f"[{num_merged}, {mlp1_in_dim}]",
                    file=sys.stderr,
                )
        else:
            num_merged = num_patches

        # LayerNorm over mlp1_in_dim
        ln_eps = graph_ops.add_constant(
            network, (1, 1), np.array([1e-5], dtype=np.float32)
        )
        hidden_state = _add_layer_norm_vision(
            network,
            hidden_state,
            mlp1_in_dim,
            mlp1_ln_w.astype(np.float32),
            mlp1_ln_b.astype(np.float32)
            if mlp1_ln_b is not None
            else np.zeros(mlp1_in_dim, dtype=np.float32),
            ln_eps,
            dtype=work_np_dtype,
        )

        # FC1: mlp1_in_dim -> intermediate
        mlp1_inter = mlp1_fc1_w.shape[0]
        fc1 = graph_ops.add_matmul_rhs_constant(
            network,
            hidden_state,
            mlp1_in_dim,
            mlp1_inter,
            np.ascontiguousarray(mlp1_fc1_w.astype(work_np_dtype).T),
            dtype=work_np_dtype,
        )
        if mlp1_fc1_b is not None:
            fc1 = graph_ops.add_bias_sum(
                network, fc1, mlp1_inter, mlp1_fc1_b.astype(work_np_dtype), dtype=work_np_dtype
            )

        # GELU activation
        gelu = network.add_activation(fc1, trt.ActivationType.GELU_ERF)

        # FC2: intermediate -> text_hidden_size
        fc2 = graph_ops.add_matmul_rhs_constant(
            network,
            gelu.get_output(0),
            mlp1_inter,
            text_hidden_size,
            np.ascontiguousarray(mlp1_fc2_w.astype(work_np_dtype).T),
            dtype=work_np_dtype,
        )
        if mlp1_fc2_b is not None:
            fc2 = graph_ops.add_bias_sum(
                network,
                fc2,
                text_hidden_size,
                mlp1_fc2_b.astype(work_np_dtype),
                dtype=work_np_dtype,
            )

        hidden_state = fc2
        # Update num_patches for output annotation
        num_patches = num_merged if merge_factor > 1 else num_patches
        if verbose:
            print(
                f"[trtmc build] Added MLP projector: {mlp1_in_dim} -> "
                f"{mlp1_inter} -> {text_hidden_size}",
                file=sys.stderr,
            )

    # Output: vision_features [num_patches, output_dim]
    output = hidden_state
    if output.dtype != trt.float32:
        output = network.add_cast(output, trt.float32).get_output(0)
    output.name = "vision_features"
    network.mark_output(output)

    if verbose:
        print(
            f"[trtmc build] Building SigLIP-2 vision engine "
            f"({num_vision_layers} layers, hidden={vision_hidden}, "
            f"patches={num_patches}) ...",
            file=sys.stderr,
        )

    plan = builder.build_serialized_network(network, trt_config)
    if plan is None:
        raise RuntimeError("SigLIP-2 vision engine build failed")

    return bytes(plan)


def _add_layer_norm_vision(
    network,
    inp,
    hidden_size,
    gamma,
    beta,
    eps_tensor,
    dtype: np.dtype = np.float32,
):
    """Add LayerNorm for vision transformer."""
    import tensorrt as trt
    from . import graph_ops

    output_dtype = inp.dtype
    if dtype != np.float32:
        inp = network.add_cast(inp, trt.float32).get_output(0)
    if eps_tensor.dtype != trt.float32:
        eps_tensor = network.add_cast(eps_tensor, trt.float32).get_output(0)
    gamma_const = graph_ops.add_constant(
        network, (1, hidden_size), gamma.reshape(1, hidden_size), dtype=np.float32
    )
    beta_const = graph_ops.add_constant(
        network, (1, hidden_size), beta.reshape(1, hidden_size), dtype=np.float32
    )

    # Mean
    mean_layer = network.add_reduce(inp, trt.ReduceOperation.AVG, 1 << 1, True)
    # Subtract mean
    sub = network.add_elementwise(inp, mean_layer.get_output(0), trt.ElementWiseOperation.SUB)
    # Variance
    sq = network.add_elementwise(
        sub.get_output(0), sub.get_output(0), trt.ElementWiseOperation.PROD
    )
    var = network.add_reduce(sq.get_output(0), trt.ReduceOperation.AVG, 1 << 1, True)
    # Add eps
    var_eps = network.add_elementwise(var.get_output(0), eps_tensor, trt.ElementWiseOperation.SUM)
    # Sqrt
    sqrt = network.add_unary(var_eps.get_output(0), trt.UnaryOperation.SQRT)
    # Divide
    normed = network.add_elementwise(
        sub.get_output(0), sqrt.get_output(0), trt.ElementWiseOperation.DIV
    )
    # Scale + shift
    scaled = network.add_elementwise(
        normed.get_output(0), gamma_const, trt.ElementWiseOperation.PROD
    )
    shifted = network.add_elementwise(
        scaled.get_output(0), beta_const, trt.ElementWiseOperation.SUM
    )
    output = shifted.get_output(0)
    if output.dtype != output_dtype:
        output = network.add_cast(output, output_dtype).get_output(0)
    return output


def _make_llama3_rope_table_half_dim(
    max_seq_length: int,
    head_dim: int,
    rope_theta: float,
    cosine: bool,
    factor: float,
    low_freq_factor: float,
    high_freq_factor: float,
    original_max_position_embeddings: int,
) -> np.ndarray:
    """Build Llama3-style native RoPE table with frequency scaling.

    Llama3 RoPE applies frequency-dependent scaling to inv_freq:
    - High-frequency dims (short wavelength): no scaling
    - Low-frequency dims (long wavelength): scale by 1/factor
    - Mid-frequency dims: smooth interpolation
    """
    half_dim = head_dim // 2

    # Standard inv_freq
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))

    # Llama3 wavelength-based scaling
    low_freq_wavelen = original_max_position_embeddings / low_freq_factor
    high_freq_wavelen = original_max_position_embeddings / high_freq_factor

    scaled_inv_freq = np.empty_like(inv_freq)
    for i, freq in enumerate(inv_freq):
        wavelen = 2.0 * np.pi / freq
        if wavelen < high_freq_wavelen:
            scaled_inv_freq[i] = freq
        elif wavelen > low_freq_wavelen:
            scaled_inv_freq[i] = freq / factor
        else:
            smooth = (original_max_position_embeddings / wavelen - low_freq_factor) / (
                high_freq_factor - low_freq_factor
            )
            scaled_inv_freq[i] = (1 - smooth) * freq / factor + smooth * freq

    # Build table [max_seq_length, head_dim // 2] for IRotaryEmbeddingLayer.
    table = np.full(
        (max_seq_length, half_dim),
        1.0 if cosine else 0.0,
        dtype=np.float32,
    )

    for pos in range(max_seq_length):
        for dim in range(half_dim):
            angle = pos * scaled_inv_freq[dim]
            table[pos, dim] = float(np.cos(angle) if cosine else np.sin(angle))

    return table


def _tokenizer_runtime_contract(model_dir: Path) -> dict[str, object]:
    """Resolve this family's exact native-tokenizer framing."""

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        use_fast=True,
    )
    default_ids = list(tokenizer.encode("hello"))
    plain_ids = list(tokenizer.encode("hello", add_special_tokens=False))
    if default_ids == plain_ids:
        prefix_ids, suffix_ids = [], []
    elif not plain_ids:
        prefix_ids, suffix_ids = default_ids, []
    else:
        frame = next(
            (
                start
                for start in range(len(default_ids) - len(plain_ids) + 1)
                if default_ids[start : start + len(plain_ids)] == plain_ids
            ),
            None,
        )
        if frame is None:
            raise RuntimeError("tokenizer special-token framing is not a prefix/suffix")
        prefix_ids = default_ids[:frame]
        suffix_ids = default_ids[frame + len(plain_ids) :]
    return {
        "tokenizer_add_special_tokens": False,
        "tokenizer_prefix_ids": prefix_ids,
        "tokenizer_suffix_ids": suffix_ids,
    }


_TASKS = frozenset(
    {"text_to_pooled_features", "text_to_embedding", "text_query_documents_to_relevance"}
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


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Build one Eagle encoder bundle."""
    if request.mtp_seq_len is not None:
        raise NotImplementedError("Eagle does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("eagle_vlm does not support max_prefill_tokens")
    if request.dynamic_kv_cache:
        raise NotImplementedError("eagle_vlm does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("eagle_vlm does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("eagle_vlm does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("eagle_vlm does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("eagle_vlm does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task not in _TASKS:
        raise ValueError(
            "eagle_vlm task must be text_to_pooled_features, text_to_embedding, "
            "or text_query_documents_to_relevance"
        )
    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if not str(config.model_type).lower().startswith("llama_nemotron_vl"):
        raise ValueError(f"Eagle does not support model_type={config.model_type!r}")
    # The engine kind follows the checkpoint, so the advertised Task must agree with it.
    if (request.task == "text_query_documents_to_relevance") != _is_reranker(config):
        raise ValueError(
            f"eagle_vlm task {request.task!r} does not match this checkpoint "
            f"(model_type={config.model_type!r})"
        )
    if request.quantization not in {None, "none", "fp8"}:
        raise NotImplementedError(f"Eagle does not support quantization={request.quantization!r}")
    if request.fp32_layers:
        raise NotImplementedError("Eagle does not support mixed-precision layers")
    quantized = request.quantization == "fp8"
    if not quantized and is_quantized_checkpoint(model_dir):
        raise ValueError(f"{model_dir} is a quantized checkpoint; build it with quantization='fp8'")
    if quantized and request.precision != "fp16":
        raise NotImplementedError("eagle_vlm fp8 quantization requires precision fp16")
    if quantized and int(request.tensor_parallel_size) != 1:
        raise NotImplementedError("eagle_vlm fp8 quantization does not support tensor parallelism")
    parallel = ParallelConfig(tp_size=int(request.tensor_parallel_size))
    parallel.validate()
    model = _EagleModel()
    from . import graph_ops

    quant_ctx = calibrate_eagle(model_dir, graph_ops, "fp8", config) if quantized else None
    weights = model.load_weights(str(model_dir), config, quant_ctx=quant_ctx)
    writer.set_header(family="eagle_vlm", task=request.task, backend=request.backend)
    if parallel.enabled:
        for rank in range(parallel.tp_size):
            writer.add_bytes(
                f"engine.rank{rank}.plan",
                model.build_engine(
                    config,
                    weights,
                    int(request.max_sequence_length or 512),
                    precision=request.precision,
                    quant_ctx=None,
                    verbose=request.verbose,
                    parallel_config=parallel.for_rank(rank),
                ),
            )
    else:
        writer.add_bytes(
            "engine.plan",
            model.build_engine(
                config,
                weights,
                int(request.max_sequence_length or 512),
                precision=request.precision,
                quant_ctx=quant_ctx,
                verbose=request.verbose,
                parallel_config=parallel,
            ),
        )
    runtime = {
        "tensor_parallel_size": parallel.tp_size,
        "vocab_size": _positive_int(config.vocab_size, "vocab_size"),
    }
    if request.task == "text_query_documents_to_relevance":
        runtime["pooling"] = config.raw["pooling"]
    runtime.update(_tokenizer_runtime_contract(model_dir))
    writer.add_json("runtime.json", runtime)
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "tokenizer.model",
    ):
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
