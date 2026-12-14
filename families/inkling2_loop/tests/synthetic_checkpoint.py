# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create a tiny synthetic Inkling2-Loop checkpoint matching real Inkling-2-Mini tensor names."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch


def _byte_level_vocab() -> dict[str, int]:
    vocab: dict[str, int] = {}
    extra = 256
    for b in range(256):
        cp = b if ((33 <= b <= 126) or (161 <= b <= 172) or b >= 174) else extra
        if cp == extra:
            extra += 1
        vocab[chr(cp)] = b
    return vocab


def write_synthetic_checkpoint(out_dir: Path, seed: int = 1234) -> Path:
    """Write a tiny valid Inkling2-Loop checkpoint with NVFP4 + MXFP8 layers and vision encoder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    h = 64
    unpadded_vocab = 280
    padded_vocab = 288
    num_layers = 4
    block_size = 1
    loop_start = 1
    loop_end = 3
    n_loop = loop_end - loop_start
    loop_passes = 3
    loop_rank = 16
    num_experts = 4
    top_k = 2
    moe_inter = 32
    head_dim = 32
    swa_head_dim = 32
    n_q = 4
    n_kv = 2
    sliding_window = 16
    rel_extent = 16
    d_rel = 8
    conv_k = 4
    sconv_k = 4

    vh = 32
    v_inter = 64
    v_heads = 2
    v_layers = 2
    v_patch = 2
    v_merge = 2
    v_posemb = 4
    v_proj_h = 48

    layer_types = ["hybrid_sliding", "hybrid_full", "hybrid_sliding", "hybrid_full"]

    config = {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "image_token_id": 269,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "vocab_size": padded_vocab,
            "unpadded_vocab_size": unpadded_vocab,
            "hidden_size": h,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": head_dim,
            "swa_num_attention_heads": n_q,
            "swa_num_key_value_heads": n_kv,
            "swa_head_dim": swa_head_dim,
            "sliding_window_size": sliding_window,
            "full_attention_interval": 2,
            "rel_extent": rel_extent,
            "d_rel": d_rel,
            "layer_types": layer_types,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 512,
            "final_logit_softcapping": 30.0,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "log_scaling_alpha": 0.1,
            "log_scaling_n_floor": 8,
            "conv_kernel_size": conv_k,
            "sconv_kernel_size": sconv_k,
            "n_layers_per_attn_res_block": block_size,
            "n_routed_experts": num_experts,
            "num_experts_per_tok": top_k,
            "moe_intermediate_size": moe_inter,
            "routed_scaling_factor": 2.0,
            "scoring_func": "sigmoid",
            "loop_layer_index_start": loop_start,
            "loop_layer_index_end": loop_end,
            "loop_num_passes": loop_passes,
            "loop_gate_rank": loop_rank,
            "eos_token_id": [267, 268],
            "pad_token_id": 270,
        },
        "vision_config": {
            "model_type": "inkling2_vision",
            "hidden_size": vh,
            "intermediate_size": v_inter,
            "num_hidden_layers": v_layers,
            "num_attention_heads": v_heads,
            "num_channels": 3,
            "patch_size": v_patch,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-5,
            "layer_scale_init_value": 0.1,
            "rope_parameters": {"rope_type": "axial", "rope_theta": 10000.0},
            "spatial_merge_size": v_merge,
            "posemb_grid_size": v_posemb,
            "projection_hidden_dim": v_proj_h,
            "projector_bias": False,
            "text_hidden_size": h,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    preproc = {
        "do_resize": False,
        "do_rescale": True,
        "do_normalize": True,
        "size": {"height": v_patch * v_merge, "width": v_patch * v_merge},
        "rescale_factor": 1.0 / 255.0,
        "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5],
    }
    (out_dir / "preprocessor_config.json").write_text(
        json.dumps(preproc, indent=2), encoding="utf-8"
    )

    tokenizer_doc = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": (
                            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
                            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
                        )
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": _byte_level_vocab(),
            "merges": [],
        },
        "added_tokens": [
            {
                "id": tid,
                "content": content,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for tid, content in [
                (256, "<|unused_256|>"),
                (257, "<|unused_257|>"),
                (258, "<|unused_258|>"),
                (259, "<|unused_259|>"),
                (260, "<|message_user|>"),
                (261, "<|message_model|>"),
                (262, "<|message_system|>"),
                (263, "<|message_tool|>"),
                (264, "<|content_text|>"),
                (265, "<|content_image|>"),
                (266, "<|content_thinking|>"),
                (267, "<|content_model_end_sampling|>"),
                (268, "<|end_message|>"),
                (269, "<|image_token|>"),
                (270, "<|pad|>"),
                *((i, f"<|unused_{i}|>") for i in range(271, unpadded_vocab)),
            ]
        ],
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tokenizer_doc), encoding="utf-8")

    def bf16(shape: tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
        return torch.from_numpy((rng.standard_normal(shape) * scale).astype(np.float32)).to(
            torch.bfloat16
        )

    def fp32(shape: tuple[int, ...], scale: float = 0.05) -> torch.Tensor:
        return torch.from_numpy((rng.standard_normal(shape) * scale).astype(np.float32))

    tensors: dict[str, torch.Tensor] = {
        "model.llm.embed.weight": bf16((padded_vocab, h)),
        "model.llm.embed_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "model.llm.norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "model.llm.unembed.weight": bf16((padded_vocab, h)),
        "model.llm.attn_res.output_query": fp32((h,)),
        "model.llm.middle_cycle_cross_pass_queries": fp32((2 * n_loop, h)),
        "model.llm.middle_cycle_cross_pass_kv_queries": fp32((2 * n_loop, h)),
        # Vision encoder
        "model.visual.backbone.embeddings.class_embedding": bf16((vh,)),
        "model.visual.backbone.embeddings.cls_position_embedding": bf16((vh,)),
        "model.visual.backbone.embeddings.patch_embedding.weight": bf16(
            (vh, 3 * v_patch * v_patch)
        ),
        "model.visual.backbone.embeddings.position_embedding": bf16((v_posemb * v_posemb, vh)),
        "model.visual.backbone.ln_pre.weight": torch.ones((vh,), dtype=torch.bfloat16),
        "model.visual.backbone.ln_pre.bias": torch.zeros((vh,), dtype=torch.bfloat16),
        "model.visual.proj_in.weight": bf16((v_proj_h, v_merge * v_merge * vh)),
        "model.visual.proj_out.weight": bf16((h, v_proj_h)),
    }
    for vi in range(v_layers):
        vp = f"model.visual.backbone.layers.{vi}"
        tensors[f"{vp}.ln_1.weight"] = torch.ones((vh,), dtype=torch.bfloat16)
        tensors[f"{vp}.ln_1.bias"] = torch.zeros((vh,), dtype=torch.bfloat16)
        tensors[f"{vp}.ln_2.weight"] = torch.ones((vh,), dtype=torch.bfloat16)
        tensors[f"{vp}.ln_2.bias"] = torch.zeros((vh,), dtype=torch.bfloat16)
        tensors[f"{vp}.ls_1.gamma"] = torch.full((vh,), 0.1, dtype=torch.bfloat16)
        tensors[f"{vp}.ls_2.gamma"] = torch.full((vh,), 0.1, dtype=torch.bfloat16)
        tensors[f"{vp}.self_attn.q_proj.weight"] = bf16((vh, vh))
        tensors[f"{vp}.self_attn.q_proj.bias"] = bf16((vh,))
        tensors[f"{vp}.self_attn.k_proj.weight"] = bf16((vh, vh))
        tensors[f"{vp}.self_attn.k_proj.bias"] = bf16((vh,))
        tensors[f"{vp}.self_attn.v_proj.weight"] = bf16((vh, vh))
        tensors[f"{vp}.self_attn.v_proj.bias"] = bf16((vh,))
        tensors[f"{vp}.self_attn.out_proj.weight"] = bf16((vh, vh))
        tensors[f"{vp}.self_attn.out_proj.bias"] = bf16((vh,))
        tensors[f"{vp}.mlp.c_fc.weight"] = bf16((v_inter, vh))
        tensors[f"{vp}.mlp.c_fc.bias"] = bf16((v_inter,))
        tensors[f"{vp}.mlp.c_proj.weight"] = bf16((vh, v_inter))
        tensors[f"{vp}.mlp.c_proj.bias"] = bf16((vh,))

    kv_dim = n_kv * head_dim
    for li in range(num_layers):
        p = f"model.llm.layers.{li}"
        is_sliding = layer_types[li] == "hybrid_sliding"
        if li > 0:
            tensors[f"model.llm.attn_res.attn_queries.{li - 1}"] = fp32(
                (h,) if is_sliding else (3, h)
            )
        tensors[f"model.llm.attn_res.mlp_queries.{li}"] = fp32((h,))

        if is_sliding:
            tensors[f"{p}.attn_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
            tensors[f"{p}.attn.k_sconv.weight"] = fp32((kv_dim, 1, sconv_k))
            tensors[f"{p}.attn.v_sconv.weight"] = fp32((kv_dim, 1, sconv_k))
        else:
            tensors[f"{p}.q_input_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
            tensors[f"{p}.k_input_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
            tensors[f"{p}.v_input_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
            tensors[f"{p}.attn.k_sconv.static_w"] = bf16((sconv_k, kv_dim))
            tensors[f"{p}.attn.k_sconv.weight_proj"] = bf16((n_kv * sconv_k, h))
            tensors[f"{p}.attn.v_sconv.static_w"] = bf16((sconv_k, kv_dim))
            tensors[f"{p}.attn.v_sconv.weight_proj"] = bf16((n_kv * sconv_k, h))

        tensors[f"{p}.attn.wq_du.weight"] = bf16((n_q * head_dim, h))
        tensors[f"{p}.attn.wk_dv.weight"] = bf16((kv_dim, h))
        tensors[f"{p}.attn.wv_dv.weight"] = bf16((kv_dim, h))
        tensors[f"{p}.attn.wo_ud.weight"] = bf16((h, n_q * head_dim))
        tensors[f"{p}.attn.gate_attn.weight"] = bf16((n_q * head_dim, h))
        tensors[f"{p}.attn.attn_sink_proj.weight"] = bf16((n_q, h))
        tensors[f"{p}.attn.q_l2_clip.scale"] = torch.ones((n_q, head_dim), dtype=torch.bfloat16)
        tensors[f"{p}.attn.wr_du.weight"] = bf16((n_q * d_rel, h))
        tensors[f"{p}.attn.rel_l2_clip.scale"] = torch.ones((n_q, d_rel), dtype=torch.bfloat16)
        rext = sliding_window if is_sliding else rel_extent
        tensors[f"{p}.attn.rel_logits_proj.proj"] = bf16((d_rel, rext))

        tensors[f"{p}.attn_sconv.weight"] = fp32((h, 1, conv_k))
        tensors[f"{p}.mlp_sconv.weight"] = fp32((h, 1, conv_k))
        tensors[f"{p}.mlp_norm.weight"] = torch.ones((h,), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate.weight"] = fp32((num_experts, h))
        tensors[f"{p}.mlp.gate.bias"] = fp32((num_experts,))

        if loop_start <= li < loop_end:
            for name in ("attn", "k", "v", "mlp"):
                tensors[f"{p}.controllers.{name}.down_weight"] = bf16((loop_rank, 2 * h))
                tensors[f"{p}.controllers.{name}.forget_weight"] = fp32((h, loop_rank))
                tensors[f"{p}.controllers.{name}.gain_weight"] = fp32((h, loop_rank))

        ep = f"{p}.mlp.experts"
        if li % 2 == 0:
            tensors[f"{ep}.w13_weight"] = torch.from_numpy(
                rng.integers(0, 256, size=(num_experts, 2 * moe_inter, h // 2), dtype=np.uint8)
            )
            tensors[f"{ep}.w13_weight_scale"] = torch.full(
                (num_experts, 2 * moe_inter, h // 16), 0.25, dtype=torch.float8_e4m3fn
            )
            tensors[f"{ep}.w13_weight_amax"] = torch.full((num_experts,), 1.0, dtype=torch.float32)
            tensors[f"{ep}.w13_weight_outer_scale_denominator"] = torch.tensor(
                [6.0], dtype=torch.float32
            )
            tensors[f"{ep}.w2_weight"] = torch.from_numpy(
                rng.integers(0, 256, size=(num_experts, h, moe_inter // 2), dtype=np.uint8)
            )
            tensors[f"{ep}.w2_weight_scale"] = torch.full(
                (num_experts, h, moe_inter // 16), 0.25, dtype=torch.float8_e4m3fn
            )
            tensors[f"{ep}.w2_weight_amax"] = torch.full((num_experts,), 1.0, dtype=torch.float32)
            tensors[f"{ep}.w2_weight_outer_scale_denominator"] = torch.tensor(
                [6.0], dtype=torch.float32
            )
        else:
            tensors[f"{ep}.w13_weight"] = torch.from_numpy(
                (rng.standard_normal((num_experts, 2 * moe_inter, h)) * 0.25).astype(np.float32)
            ).to(torch.float8_e4m3fn)
            tensors[f"{ep}.w13_weight_scale"] = torch.full(
                (num_experts, 2 * moe_inter, h // 32), 125, dtype=torch.uint8
            )
            tensors[f"{ep}.w2_weight"] = torch.from_numpy(
                (rng.standard_normal((num_experts, h, moe_inter)) * 0.25).astype(np.float32)
            ).to(torch.float8_e4m3fn)
            tensors[f"{ep}.w2_weight_scale"] = torch.full(
                (num_experts, h, moe_inter // 32), 125, dtype=torch.uint8
            )

    save_file(tensors, str(out_dir / "model.safetensors"))
    return out_dir
