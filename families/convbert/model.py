# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ConvBERT family plugin — encoder-only with mixed attention and span-based dynamic convolution.

ConvBERT uses:
  - Learned absolute position embeddings
  - Token type embeddings (segment A/B)
  - LayerNorm (with beta) instead of RMSNorm
  - HYBRID attention: standard multi-head self-attention on HALF the heads,
    span-based dynamic convolution on the other half
  - SeparableConv1D (depthwise + pointwise) for key_conv_attn
  - Dynamic convolution kernels generated per-position via softmax
  - Unfold/im2col for sliding window feature extraction
  - POST-norm (residual then LayerNorm), not pre-norm
  - 2-projection MLP (fc1/fc2) with GELU activation
  - Output projection maps concatenated [attn_context, conv_context] back to hidden_size

Architecture details (conv-bert-base):
  - hidden_size=768, num_attention_heads=12, head_ratio=2
  - Effective attention heads = num_attention_heads // head_ratio = 6
  - attention_head_size = (hidden_size // effective_heads) // 2 = 64
  - all_head_size = effective_heads * attention_head_size = 384
  - Q,K,V project to all_head_size=384 (not full hidden_size)
  - conv_kernel_size=9 for dynamic convolution
  - Output: concat(attn[seq,384], conv[seq,384]) = [seq,768] -> dense -> hidden
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pathlib import Path

import numpy as np

from .config import ModelConfig
from .parallel import ParallelConfig
from .checkpoint_mapper import (
    WeightDict,
    _open_torch_checkpoint,
    _load_tensor,
    _has_tensor,
)
from .parallel import normalize_parallel_config


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


class _ConvBertModel:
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
        max_pos = config.max_position_embeddings
        type_vocab_size = config.raw.get("type_vocab_size", 2)
        embedding_size = config.raw.get("embedding_size", hidden)

        # ConvBERT specific config
        head_ratio = config.raw.get("head_ratio", 2)
        num_attention_heads = config.num_attention_heads
        conv_kernel_size = config.raw.get("conv_kernel_size", 9)

        new_num_attention_heads = num_attention_heads // head_ratio
        if new_num_attention_heads < 1:
            new_num_attention_heads = 1
        attention_head_size = (hidden // new_num_attention_heads) // 2
        all_head_size = new_num_attention_heads * attention_head_size

        weights = WeightDict()

        # Store ConvBERT-specific config in weights for the builder
        weights["_convbert_new_num_heads"] = np.array([new_num_attention_heads], dtype=np.int32)
        weights["_convbert_head_size"] = np.array([attention_head_size], dtype=np.int32)
        weights["_convbert_all_head_size"] = np.array([all_head_size], dtype=np.int32)
        weights["_convbert_conv_kernel_size"] = np.array([conv_kernel_size], dtype=np.int32)

        # Detect prefix
        if _has_tensor(readers, "convbert.embeddings.word_embeddings.weight"):
            root = "convbert"
        elif _has_tensor(readers, "embeddings.word_embeddings.weight"):
            root = ""
        else:
            root = "convbert"

        def _pfx(key):
            return f"{root}.{key}" if root else key

        # Word embedding
        embedding = _load_tensor(readers, _pfx("embeddings.word_embeddings.weight"))
        assert embedding.shape == (vocab, embedding_size), (
            f"Embedding shape {embedding.shape} != ({vocab}, {embedding_size})"
        )
        weights["embedding"] = embedding.astype(np.float32)

        # Position embedding
        pos_embed = _load_tensor(readers, _pfx("embeddings.position_embeddings.weight"))
        assert pos_embed.shape == (max_pos, embedding_size), (
            f"Position embedding shape {pos_embed.shape} != ({max_pos}, {embedding_size})"
        )
        weights["position_embedding"] = pos_embed.astype(np.float32)

        # Token type embedding
        tt_embed = _load_tensor(readers, _pfx("embeddings.token_type_embeddings.weight"))
        assert tt_embed.shape == (type_vocab_size, embedding_size), (
            f"Token type embedding shape {tt_embed.shape} != ({type_vocab_size}, {embedding_size})"
        )
        weights["token_type_embedding"] = tt_embed.astype(np.float32)

        # Embedding LayerNorm
        embed_ln_w = _load_tensor(readers, _pfx("embeddings.LayerNorm.weight"))
        embed_ln_b = _load_tensor(readers, _pfx("embeddings.LayerNorm.bias"))
        weights["embed_norm"] = embed_ln_w.astype(np.float32)
        weights["embed_norm_beta"] = embed_ln_b.astype(np.float32)

        for layer_idx in range(num_layers):
            prefix = f"layer.{layer_idx}"
            hf_prefix = _pfx(f"encoder.layer.{layer_idx}")

            # Q, K, V projections
            q_w = _load_tensor(readers, f"{hf_prefix}.attention.self.query.weight")
            k_w = _load_tensor(readers, f"{hf_prefix}.attention.self.key.weight")
            v_w = _load_tensor(readers, f"{hf_prefix}.attention.self.value.weight")

            weights[f"{prefix}.w_q"] = np.ascontiguousarray(q_w.T.astype(np.float32))
            weights[f"{prefix}.w_k"] = np.ascontiguousarray(k_w.T.astype(np.float32))
            weights[f"{prefix}.w_v"] = np.ascontiguousarray(v_w.T.astype(np.float32))

            # QKV biases
            weights[f"{prefix}.q_bias"] = _load_tensor(
                readers, f"{hf_prefix}.attention.self.query.bias"
            ).astype(np.float32)
            weights[f"{prefix}.k_bias"] = _load_tensor(
                readers, f"{hf_prefix}.attention.self.key.bias"
            ).astype(np.float32)
            weights[f"{prefix}.v_bias"] = _load_tensor(
                readers, f"{hf_prefix}.attention.self.value.bias"
            ).astype(np.float32)

            # ConvBERT-specific: SeparableConv1D weights
            sep_dw = _load_tensor(
                readers, f"{hf_prefix}.attention.self.key_conv_attn_layer.depthwise.weight"
            )
            sep_pw = _load_tensor(
                readers, f"{hf_prefix}.attention.self.key_conv_attn_layer.pointwise.weight"
            )
            sep_bias = _load_tensor(readers, f"{hf_prefix}.attention.self.key_conv_attn_layer.bias")

            weights[f"{prefix}.sep_conv_dw"] = sep_dw.astype(np.float32)
            weights[f"{prefix}.sep_conv_pw"] = sep_pw.astype(np.float32)
            weights[f"{prefix}.sep_conv_bias"] = sep_bias.squeeze(-1).astype(np.float32)

            # conv_kernel_layer: linear [all_head_size -> num_heads * kernel_size]
            ck_w = _load_tensor(readers, f"{hf_prefix}.attention.self.conv_kernel_layer.weight")
            ck_b = _load_tensor(readers, f"{hf_prefix}.attention.self.conv_kernel_layer.bias")
            weights[f"{prefix}.conv_kernel_w"] = np.ascontiguousarray(ck_w.T.astype(np.float32))
            weights[f"{prefix}.conv_kernel_bias"] = ck_b.astype(np.float32)

            # conv_out_layer: linear [hidden -> all_head_size]
            co_w = _load_tensor(readers, f"{hf_prefix}.attention.self.conv_out_layer.weight")
            co_b = _load_tensor(readers, f"{hf_prefix}.attention.self.conv_out_layer.bias")
            weights[f"{prefix}.conv_out_w"] = np.ascontiguousarray(co_w.T.astype(np.float32))
            weights[f"{prefix}.conv_out_bias"] = co_b.astype(np.float32)

            # Output projection
            o_w = _load_tensor(readers, f"{hf_prefix}.attention.output.dense.weight")
            weights[f"{prefix}.w_o"] = np.ascontiguousarray(o_w.T.astype(np.float32))
            weights[f"{prefix}.o_bias"] = _load_tensor(
                readers, f"{hf_prefix}.attention.output.dense.bias"
            ).astype(np.float32)

            # Post-attention LayerNorm
            attn_ln_w = _load_tensor(readers, f"{hf_prefix}.attention.output.LayerNorm.weight")
            attn_ln_b = _load_tensor(readers, f"{hf_prefix}.attention.output.LayerNorm.bias")
            weights[f"{prefix}.post_attn_norm"] = attn_ln_w.astype(np.float32)
            weights[f"{prefix}.post_attn_norm_beta"] = attn_ln_b.astype(np.float32)

            # FFN
            fc1_w = _load_tensor(readers, f"{hf_prefix}.intermediate.dense.weight")
            fc1_b = _load_tensor(readers, f"{hf_prefix}.intermediate.dense.bias")
            fc2_w = _load_tensor(readers, f"{hf_prefix}.output.dense.weight")
            fc2_b = _load_tensor(readers, f"{hf_prefix}.output.dense.bias")

            weights[f"{prefix}.w_fc1"] = np.ascontiguousarray(fc1_w.T.astype(np.float32))
            weights[f"{prefix}.fc1_bias"] = fc1_b.astype(np.float32)
            weights[f"{prefix}.w_fc2"] = np.ascontiguousarray(fc2_w.T.astype(np.float32))
            weights[f"{prefix}.fc2_bias"] = fc2_b.astype(np.float32)

            # Output LayerNorm
            out_ln_w = _load_tensor(readers, f"{hf_prefix}.output.LayerNorm.weight")
            out_ln_b = _load_tensor(readers, f"{hf_prefix}.output.LayerNorm.bias")
            weights[f"{prefix}.output_norm"] = out_ln_w.astype(np.float32)
            weights[f"{prefix}.output_norm_beta"] = out_ln_b.astype(np.float32)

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
        parallel_config=None,
    ) -> bytes:
        parallel = normalize_parallel_config(parallel_config)
        if parallel.enabled:
            parallel.validate()
            if quant_ctx is not None:
                raise ValueError("ConvBERT tensor-parallel builds do not support quantization")
            from .tp_builder import build_tp_convbert_encoder_engine

            return build_tp_convbert_encoder_engine(
                config,
                weights,
                max_seq_length=max_cache_length,
                verbose=verbose,
                parallel_config=parallel,
            )

        from .builder import build_convbert_encoder_engine

        return build_convbert_encoder_engine(
            config,
            weights,
            max_seq_length=max_cache_length,
            precision=precision,
            quant_ctx=quant_ctx,
            verbose=verbose,
        )


_BUNDLE_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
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


def _tokenizer_runtime_contract(model_dir: Path) -> dict[str, object]:
    """Resolve this family's exact native-tokenizer framing."""

    import tempfile

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        use_fast=True,
    )
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=model_dir,
                prefix=".trtmc-convbert-tokenizer-",
                suffix=".json",
                delete=False,
            ) as output:
                temporary_path = Path(output.name)
            tokenizer.backend_tokenizer.save(str(temporary_path))
            if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
                raise RuntimeError("tokenizer conversion did not create tokenizer.json")
            temporary_path.replace(tokenizer_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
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


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("convbert does not support dynamic_kv_cache")

    if request.image_height is not None:
        raise NotImplementedError("convbert does not support image_height")

    if request.image_width is not None:
        raise NotImplementedError("convbert does not support image_width")

    if request.video_num_frames is not None:
        raise NotImplementedError("convbert does not support video_num_frames")

    if request.max_batch_size != 1:
        raise NotImplementedError("convbert does not support max_batch_size")

    if request.context_parallel_size != 1:
        raise ValueError("this family does not support context parallelism")

    if request.task not in {"text_to_pooled_features", "text_to_embedding"}:
        raise ValueError("convbert task must be text_to_pooled_features or text_to_embedding")
    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    if str(config.model_type).lower() != "convbert":
        raise ValueError(
            f"ConvBERT builder requires model_type='convbert', got {config.model_type!r}"
        )
    precision = str(request.precision).lower()
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("ConvBERT precision must be fp32, fp16, or bf16")
    max_sequence_length = _positive_int(
        request.max_sequence_length or min(config.max_position_embeddings, 512),
        "max_sequence_length",
    )
    if max_sequence_length > config.max_position_embeddings:
        raise ValueError("ConvBERT max_sequence_length exceeds checkpoint capacity")
    quantization = None if request.quantization in {None, "none"} else request.quantization
    if quantization is not None and quantization != "fp8":
        raise NotImplementedError(
            f"ConvBERT supports quantization fp8 or none; got {request.quantization!r}"
        )
    if quantization is not None and precision != "fp16":
        raise ValueError(f"ConvBERT FP8 needs precision fp16, got {precision!r}")
    if request.fp32_layers:
        raise NotImplementedError("ConvBERT does not expose mixed-precision layers")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("ConvBERT does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("convbert does not support max_prefill_tokens")
    parallel = ParallelConfig(
        tp_size=_positive_int(request.tensor_parallel_size, "tensor_parallel_size")
    )
    parallel.validate()
    if quantization is not None and parallel.enabled:
        raise ValueError("ConvBERT tensor-parallel builds do not support quantization")
    model = _ConvBertModel()
    quant_ctx = None
    if quantization is not None:
        from .quantization import calibrate_convbert, refuse_quantized_checkpoint

        readers = _open_torch_checkpoint(model_dir)
        refuse_quantized_checkpoint(config, model_dir, readers.tensor_map)
        del readers
    weights = model.load_weights(str(model_dir), config)
    if quantization is not None:
        quant_ctx = calibrate_convbert(config, weights, quantization, precision=precision)
    writer.set_header(family="convbert", task=request.task, backend=request.backend)
    if parallel.enabled:
        for rank in range(parallel.tp_size):
            plan = model.build_engine(
                config,
                weights,
                max_sequence_length,
                precision=precision,
                quant_ctx=None,
                verbose=bool(request.verbose),
                parallel_config=parallel.for_rank(rank),
            )
            writer.add_bytes(f"engine.rank{rank}.plan", plan)
    else:
        plan = model.build_engine(
            config,
            weights,
            max_sequence_length,
            precision=precision,
            quant_ctx=quant_ctx,
            verbose=bool(request.verbose),
            parallel_config=parallel,
        )
        writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            **_tokenizer_runtime_contract(model_dir),
            "tensor_parallel_size": parallel.tp_size,
            "vocab_size": int(config.vocab_size),
        },
    )
    for filename in _BUNDLE_FILES:
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
