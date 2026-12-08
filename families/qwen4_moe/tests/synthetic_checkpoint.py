# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic tiny Qwen4-MoE checkpoint generator for fast CPU and GPU unit/parity tests."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors.numpy import save_file


def _byte_unicode_map() -> list[str]:
    result: list[str] = []
    extra = 256
    for b in range(256):
        if (33 <= b <= 126) or (161 <= b <= 172) or (b >= 174):
            result.append(chr(b))
        else:
            result.append(chr(extra))
            extra += 1
    return result


def build_tiny_tokenizer_json() -> dict:
    """Create a minimal valid Qwen4 BPE tokenizer.json with 256 byte tokens + 9 control tokens."""
    b2u = _byte_unicode_map()
    vocab = {b2u[i]: i for i in range(256)}
    vocab["he"] = 256
    vocab["ll"] = 257
    vocab["hell"] = 258
    vocab["hello"] = 259
    specials = [
        ("<|endoftext|>", True),
        ("<|im_start|>", True),
        ("<|im_end|>", True),
        ("<|vision_start|>", True),
        ("<|vision_end|>", True),
        ("<|image_pad|>", True),
        ("<|video_pad|>", True),
        ("<think>", True),
        ("</think>", True),
    ]
    added = [
        {
            "id": 260 + idx,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": is_sp,
        }
        for idx, (tok, is_sp) in enumerate(specials)
    ]
    bl = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": pattern},
                    "behavior": "Isolated",
                    "invert": False,
                },
                bl,
            ],
        },
        "post_processor": bl,
        "decoder": bl,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": ["h e", "l l", "he ll", "hell o"],
        },
    }


def create_tiny_qwen4_moe_checkpoint(
    directory: Path,
    *,
    seed: int = 7,
    indexer_budget: int = 8,
    indexer_compress_ratio: int = 4,
    num_layers: int = 4,
    enable_ple: bool = True,
) -> Path:
    """Write a complete, deterministic BF16 tiny Qwen4-MoE checkpoint to ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    vocab_size = 272  # >= 269 tokenizer entries
    hidden = 32
    hc_count = 4
    hc_lowrank = 16
    hc_hidden = hc_count * hidden
    n_heads = 4
    kv_heads = 2
    head_dim = 16
    rotary_dim = 12  # partial_rotary_factor = 0.75 -> half_rot = 6 -> mrope_section [2, 2, 2]
    idx_heads = 2
    idx_dim = 16
    lin_k_heads = 2
    lin_v_heads = 4
    lin_k_dim = 8
    lin_v_dim = 8
    lin_conv_dim = 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim
    lin_kernel = 4
    num_experts = 4
    top_k = 2
    moe_inter = 16
    shared_inter = 16
    ple_heads_per_ngram = 2
    ple_num_heads = 4  # (ngram_size=3 - 1) * 2
    ple_head_dim = hidden // ple_num_heads
    ple_kernel = 4

    vis_depth = 2
    vis_hidden = 32
    vis_inter = 64
    vis_heads = 4
    vis_patch = 8
    vis_temporal = 2
    vis_merge = 2
    vis_positions = 16  # 4x4 grid

    layer_types = [
        "linear_attention" if (i + 1) % 4 else "full_attention" for i in range(num_layers)
    ]
    if "full_attention" not in layer_types:
        layer_types[-1] = "full_attention"
    ple_layer_ids = [2] if (enable_ple and num_layers >= 2) else []

    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "language_model_only": False,
        "tie_word_embeddings": False,
        "image_token_id": 265,
        "video_token_id": 266,
        "vision_start_token_id": 263,
        "vision_end_token_id": 264,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "dtype": "bfloat16",
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "hidden_act": "silu",
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": False,
            "attention_bias": False,
            "layer_types": layer_types,
            "hc_count": hc_count,
            "hc_lowrank": hc_lowrank,
            "linear_conv_kernel_dim": lin_kernel,
            "linear_key_head_dim": lin_k_dim,
            "linear_value_head_dim": lin_v_dim,
            "linear_num_key_heads": lin_k_heads,
            "linear_num_value_heads": lin_v_heads,
            "output_gate_type": "sigmoid",
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "norm_topk_prob": True,
            "indexer_n_heads": idx_heads,
            "indexer_kv_heads": 1,
            "indexer_head_dim": idx_dim,
            "indexer_budget": indexer_budget,
            "indexer_compress_ratio": indexer_compress_ratio,
            "ple_layer_ids": ple_layer_ids,
            "ple_embed_dim": hidden,
            "ple_conv_kernel_size": ple_kernel,
            "ngram_size": 3,
            "heads_per_ngram": ple_heads_per_ngram,
            "eos_token_id": 260,
            "bos_token_id": 260,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": rotary_dim / head_dim,
                "mrope_interleaved": True,
                "mrope_section": [2, 2, 2],
            },
        },
        "vision_config": {
            "model_type": "qwen4_moe_vision",
            "depth": vis_depth,
            "hidden_size": vis_hidden,
            "intermediate_size": vis_inter,
            "num_heads": vis_heads,
            "in_channels": 3,
            "patch_size": vis_patch,
            "spatial_merge_size": vis_merge,
            "temporal_patch_size": vis_temporal,
            "out_hidden_size": hidden,
            "num_position_embeddings": vis_positions,
            "hidden_act": "gelu_pytorch_tanh",
            "deepstack_visual_indexes": [],
        },
    }

    (directory / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (directory / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [262, 260], "bos_token_id": 260}, indent=2), encoding="utf-8"
    )
    pre_cfg = {
        "patch_size": vis_patch,
        "temporal_patch_size": vis_temporal,
        "merge_size": vis_merge,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
        "size": {"shortest_edge": 256, "longest_edge": 16384},
    }
    (directory / "preprocessor_config.json").write_text(
        json.dumps(pre_cfg, indent=2), encoding="utf-8"
    )
    (directory / "video_preprocessor_config.json").write_text(
        json.dumps(pre_cfg, indent=2), encoding="utf-8"
    )
    compat = directory / "tokenizer-compat"
    compat.mkdir(exist_ok=True)
    (compat / "tokenizer.json").write_text(
        json.dumps(build_tiny_tokenizer_json(), indent=2), encoding="utf-8"
    )

    def _bf16(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return rng.normal(0.0, scale, size=shape).astype(np.float32).astype(ml_dtypes.bfloat16)

    tensors: dict[str, np.ndarray] = {}
    tensors["model.language_model.embed_tokens.weight"] = _bf16((vocab_size, hidden), 0.15)
    tensors["lm_head.weight"] = _bf16((vocab_size, hidden), 0.15)

    def _add_hc(prefix: str, with_inject: bool) -> None:
        tensors[f"{prefix}.hc_norm.weight"] = _bf16((hc_hidden,), 0.05)
        tensors[f"{prefix}.input_mix_weight_down.weight"] = _bf16((hc_lowrank, hc_hidden), 0.08)
        tensors[f"{prefix}.input_mix_weight_up.weight"] = _bf16((hc_hidden, hc_lowrank), 0.08)
        if with_inject:
            tensors[f"{prefix}.block_inject_weight.weight"] = _bf16((hc_count, hc_hidden), 0.08)

    _add_hc("model.language_model.hyper_connection_mixer", with_inject=False)

    for i, kind in enumerate(layer_types):
        lp = f"model.language_model.layers.{i}"
        _add_hc(f"{lp}.attn_hyper_connection", with_inject=True)
        _add_hc(f"{lp}.mlp_hyper_connection", with_inject=True)

        if i + 1 in ple_layer_ids:
            pp = f"{lp}.ple"
            tensors[f"{pp}.key_proj.weight"] = _bf16((hc_hidden, hidden), 0.08)
            tensors[f"{pp}.value_proj.weight"] = _bf16((hidden, hidden), 0.08)
            tensors[f"{pp}.norm_key.weight"] = _bf16((hc_hidden,), 0.05)
            tensors[f"{pp}.norm_query.weight"] = _bf16((hc_hidden,), 0.05)
            tensors[f"{pp}.norm_conv.weight"] = _bf16((hc_hidden,), 0.05)
            tensors[f"{pp}.conv1d.weight"] = _bf16((hc_hidden, 1, ple_kernel), 0.08)
            head_sizes = np.array([31, 37, 41, 43], dtype=np.int64)
            head_offsets = np.array([0, 31, 68, 109], dtype=np.int64)
            total_rows = 160  # padded >= 152
            tensors[f"{pp}.ple_embedding.layer_multipliers"] = np.array(
                [1315423911, 2654435761, 374761393], dtype=np.int64
            )
            tensors[f"{pp}.ple_embedding.ngram_heads_vocab_sizes"] = head_sizes
            tensors[f"{pp}.ple_embedding.ngram_heads_offsets"] = head_offsets
            # Split across 2 shards to exercise sharded PLE loading.
            tensors[f"{pp}.ple_embedding.ngram_embedding.shard_0.weight"] = _bf16(
                (80, ple_head_dim), 0.1
            )
            tensors[f"{pp}.ple_embedding.ngram_embedding.shard_1.weight"] = _bf16(
                (total_rows - 80, ple_head_dim), 0.1
            )

        if kind == "linear_attention":
            ap = f"{lp}.linear_attn"
            tensors[f"{ap}.in_proj_qkv.weight"] = _bf16((lin_conv_dim, hidden), 0.08)
            tensors[f"{ap}.in_proj_z.weight"] = _bf16((lin_v_heads * lin_v_dim, hidden), 0.08)
            tensors[f"{ap}.in_proj_b.weight"] = _bf16((lin_v_heads, hidden), 0.08)
            tensors[f"{ap}.in_proj_a.weight"] = _bf16((lin_v_heads, hidden), 0.08)
            tensors[f"{ap}.conv1d.weight"] = _bf16((lin_conv_dim, 1, lin_kernel), 0.08)
            tensors[f"{ap}.dt_bias"] = np.ones((lin_v_heads,), dtype=np.float32).astype(
                ml_dtypes.bfloat16
            )
            tensors[f"{ap}.A_log"] = np.full((lin_v_heads,), -1.0, dtype=np.float32).astype(
                ml_dtypes.bfloat16
            )
            tensors[f"{ap}.norm.weight"] = np.ones((lin_v_dim,), dtype=np.float32).astype(
                ml_dtypes.bfloat16
            )
            tensors[f"{ap}.out_proj.weight"] = _bf16((hidden, lin_v_heads * lin_v_dim), 0.08)
        else:
            ap = f"{lp}.self_attn"
            tensors[f"{ap}.q_proj.weight"] = _bf16((n_heads * head_dim * 2, hidden), 0.08)
            tensors[f"{ap}.k_proj.weight"] = _bf16((kv_heads * head_dim, hidden), 0.08)
            tensors[f"{ap}.v_proj.weight"] = _bf16((kv_heads * head_dim, hidden), 0.08)
            tensors[f"{ap}.o_proj.weight"] = _bf16((hidden, n_heads * head_dim), 0.08)
            tensors[f"{ap}.q_norm.weight"] = _bf16((head_dim,), 0.05)
            tensors[f"{ap}.k_norm.weight"] = _bf16((head_dim,), 0.05)
            tensors[f"{ap}.indexer.index_qk_proj.weight"] = _bf16(
                ((idx_heads + 1) * idx_dim, hidden), 0.08
            )
            tensors[f"{ap}.indexer.q_layernorm.weight"] = _bf16((idx_dim,), 0.05)
            tensors[f"{ap}.indexer.k_layernorm.weight"] = _bf16((idx_dim,), 0.05)

        mp = f"{lp}.mlp"
        tensors[f"{mp}.gate.weight"] = _bf16((num_experts, hidden), 0.1)
        tensors[f"{mp}.experts.gate_up_proj"] = _bf16((num_experts, 2 * moe_inter, hidden), 0.08)
        tensors[f"{mp}.experts.down_proj"] = _bf16((num_experts, hidden, moe_inter), 0.08)
        tensors[f"{mp}.shared_expert.gate_proj.weight"] = _bf16((shared_inter, hidden), 0.08)
        tensors[f"{mp}.shared_expert.up_proj.weight"] = _bf16((shared_inter, hidden), 0.08)
        tensors[f"{mp}.shared_expert.down_proj.weight"] = _bf16((hidden, shared_inter), 0.08)
        tensors[f"{mp}.shared_expert_gate.weight"] = _bf16((1, hidden), 0.08)

    vp = "model.visual"
    tensors[f"{vp}.patch_embed.proj.weight"] = _bf16(
        (vis_hidden, 3, vis_temporal, vis_patch, vis_patch), 0.06
    )
    tensors[f"{vp}.patch_embed.proj.bias"] = _bf16((vis_hidden,), 0.02)
    tensors[f"{vp}.pos_embed.weight"] = _bf16((vis_positions, vis_hidden), 0.05)
    for b in range(vis_depth):
        bp = f"{vp}.blocks.{b}"
        tensors[f"{bp}.norm1.weight"] = np.ones((vis_hidden,), dtype=np.float32).astype(
            ml_dtypes.bfloat16
        )
        tensors[f"{bp}.norm1.bias"] = np.zeros((vis_hidden,), dtype=np.float32).astype(
            ml_dtypes.bfloat16
        )
        tensors[f"{bp}.norm2.weight"] = np.ones((vis_hidden,), dtype=np.float32).astype(
            ml_dtypes.bfloat16
        )
        tensors[f"{bp}.norm2.bias"] = np.zeros((vis_hidden,), dtype=np.float32).astype(
            ml_dtypes.bfloat16
        )
        tensors[f"{bp}.attn.qkv.weight"] = _bf16((3 * vis_hidden, vis_hidden), 0.08)
        tensors[f"{bp}.attn.qkv.bias"] = _bf16((3 * vis_hidden,), 0.02)
        tensors[f"{bp}.attn.proj.weight"] = _bf16((vis_hidden, vis_hidden), 0.08)
        tensors[f"{bp}.attn.proj.bias"] = _bf16((vis_hidden,), 0.02)
        tensors[f"{bp}.mlp.linear_fc1.weight"] = _bf16((vis_inter, vis_hidden), 0.08)
        tensors[f"{bp}.mlp.linear_fc1.bias"] = _bf16((vis_inter,), 0.02)
        tensors[f"{bp}.mlp.linear_fc2.weight"] = _bf16((vis_hidden, vis_inter), 0.08)
        tensors[f"{bp}.mlp.linear_fc2.bias"] = _bf16((vis_hidden,), 0.02)
    merged_h = vis_hidden * vis_merge * vis_merge
    tensors[f"{vp}.merger.norm.weight"] = np.ones((vis_hidden,), dtype=np.float32).astype(
        ml_dtypes.bfloat16
    )
    tensors[f"{vp}.merger.norm.bias"] = np.zeros((vis_hidden,), dtype=np.float32).astype(
        ml_dtypes.bfloat16
    )
    tensors[f"{vp}.merger.linear_fc1.weight"] = _bf16((merged_h, merged_h), 0.08)
    tensors[f"{vp}.merger.linear_fc1.bias"] = _bf16((merged_h,), 0.02)
    tensors[f"{vp}.merger.linear_fc2.weight"] = _bf16((hidden, merged_h), 0.08)
    tensors[f"{vp}.merger.linear_fc2.bias"] = _bf16((hidden,), 0.02)

    save_file(tensors, str(directory / "model.safetensors"))
    return directory
