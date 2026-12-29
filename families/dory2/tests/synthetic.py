# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic Dory2.0 checkpoint generator exercising all 3 blocks, GDP, GQA, and loop conditioning."""

from __future__ import annotations

import json
from pathlib import Path

from ml_dtypes import bfloat16 as BF16
import numpy as np
from safetensors.numpy import save_file

from families.dory2.config import Dory2Config
from families.dory2.tokenizer import TEKKEN_REGEX


def _byte_alphabet() -> list[str]:
    out: list[str] = []
    shifted = 0
    for byte in range(256):
        printable = (33 <= byte <= 126) or (161 <= byte <= 172) or byte >= 174
        cp = byte if printable else 256 + shifted
        if not printable:
            shifted += 1
        out.append(chr(cp))
    return out


def make_synthetic_tokenizer_json() -> dict:
    alpha = _byte_alphabet()
    vocab: dict[str, int] = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "<think>": 3,
        "</think>": 4,
    }
    next_id = len(vocab)
    for ch in alpha:
        vocab[ch] = next_id
        next_id += 1

    sp = alpha[ord(" ")]
    extra_tokens = [
        "he",
        "ll",
        "hell",
        "hello",
        sp + "w",
        sp + "wo",
        sp + "world",
        "Ja",
        "Jan",
        "Feb",
        "Mar",
    ]
    for tok in extra_tokens:
        vocab[tok] = next_id
        next_id += 1

    added = [
        {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        {"id": 3, "content": "<think>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False},
        {"id": 4, "content": "</think>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False},
    ]
    merges = [
        "h e",
        "l l",
        "he ll",
        "hell o",
        f"{sp} w",
        f"{sp}w o",
        "J a",
        "Ja n",
    ]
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
                    "pattern": {"Regex": TEKKEN_REGEX},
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
        "post_processor": None,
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
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }


def make_synthetic_checkpoint(
    directory: Path,
    *,
    seed: int = 7,
    vocab_size: int = 272,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    n_recurrent_loops: int = 4,
    max_position_embeddings: int = 256,
) -> tuple[Dory2Config, dict[str, np.ndarray]]:
    """Create a tiny valid BF16 Dory2 checkpoint on disk."""
    directory.mkdir(parents=True, exist_ok=True)
    tok = make_synthetic_tokenizer_json()
    assert len(tok["model"]["vocab"]) <= vocab_size

    layer_types = [
        "linear_attention", "mlp", "full_attention",
        "linear_attention", "mlp", "full_attention",
        "linear_attention", "mlp", "full_attention",
    ]
    config_dict = {
        "architectures": ["Dory2ForCausalLM"],
        "model_type": "dory2",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": len(layer_types),
        "n_input_layers": 3,
        "n_recurrent_layers": 3,
        "n_output_layers": 3,
        "n_recurrent_loops": n_recurrent_loops,
        "layer_types": layer_types,
        "recurrent_kv_cache_mode": "per_loop",
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "attention_bias": False,
        "mlp_bias": False,
        "hidden_act": "relu2",
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": max_position_embeddings,
        "tie_word_embeddings": False,
        "dtype": "bfloat16",
        "bos_token_id": 1,
        "eos_token_id": 2,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_num_householder": 3,
        "loop_conditioning": True,
        "loop_conditioning_hidden_size": 32,
        "loop_conditioning_max_loops": n_recurrent_loops,
        "loop_adapter_rank": 4,
        "loop_input_mixing": True,
        "loop_seam": True,
        "state_update_alpha_init": 1.0,
    }
    cfg = Dory2Config.from_dict(config_dict)
    rng = np.random.default_rng(seed)

    def bf16(shape: tuple[int, ...], scale: float = 0.08) -> np.ndarray:
        return (rng.standard_normal(shape).astype(np.float32) * scale).astype(BF16)

    def bf16_ones(shape: tuple[int, ...], jitter: float = 0.05) -> np.ndarray:
        return (1.0 + rng.standard_normal(shape).astype(np.float32) * jitter).astype(BF16)

    h = cfg.hidden_size
    cd = cfg.loop_conditioning_hidden_size
    weights: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": bf16((cfg.vocab_size, h), 0.25),
        "model.norm_f.weight": bf16_ones((h,)),
        "lm_head.weight": bf16((cfg.vocab_size, h), 0.20),
        "model.loop_conditioner.mlp.0.weight": bf16((cd, 2 * cd), 0.12),
        "model.loop_conditioner.mlp.0.bias": bf16((cd,), 0.05),
        "model.loop_conditioner.mlp.2.weight": bf16((cd, cd), 0.12),
        "model.loop_conditioner.mlp.2.bias": bf16((cd,), 0.05),
        "model.loop_seam.entry_norm.weight": bf16_ones((h,)),
        "model.loop_seam.entry_gamma.weight": bf16((h, cd), 0.06),
        "model.loop_seam.entry_gamma.bias": bf16((h,), 0.03),
        "model.loop_seam.entry_beta.weight": bf16((h, cd), 0.06),
        "model.loop_seam.entry_beta.bias": bf16((h,), 0.03),
        "model.loop_seam.input_mix.weight": bf16((h, cd), 0.06),
        "model.loop_seam.input_mix.bias": bf16((h,), 0.03),
        "model.loop_seam.exit_gate.weight": bf16((h, cd), 0.06),
        "model.loop_seam.exit_gate.bias": bf16((h,), 0.03),
        "model.state_update.proj.weight": bf16((h, h), 0.08),
        "model.state_update.proj.bias": bf16((h,), 0.05),
        "model.state_update.base_alpha_raw": (
            rng.uniform(-0.5, 0.8, size=(h,)).astype(np.float32)
        ).astype(BF16),
    }

    for i, kind in enumerate(cfg.layer_types):
        p = f"model.layers.{i}"
        weights[f"{p}.norm.weight"] = bf16_ones((h,))
        if kind == "full_attention":
            weights[f"{p}.mixer.q_proj.weight"] = bf16((cfg.q_width, h), 0.10)
            weights[f"{p}.mixer.k_proj.weight"] = bf16((cfg.kv_width, h), 0.10)
            weights[f"{p}.mixer.v_proj.weight"] = bf16((cfg.kv_width, h), 0.10)
            weights[f"{p}.mixer.o_proj.weight"] = bf16((h, cfg.q_width), 0.10)
        elif kind == "linear_attention":
            weights[f"{p}.mixer.q_proj.weight"] = bf16((cfg.key_width, h), 0.10)
            weights[f"{p}.mixer.k_proj.weight"] = bf16(
                (cfg.linear_num_householder * cfg.key_width, h), 0.10
            )
            weights[f"{p}.mixer.v_proj.weight"] = bf16(
                (cfg.linear_num_householder * cfg.value_width, h), 0.10
            )
            weights[f"{p}.mixer.z_proj.weight"] = bf16((cfg.value_width, h), 0.10)
            weights[f"{p}.mixer.b_proj.weight"] = bf16(
                (cfg.linear_num_householder * cfg.linear_num_value_heads, h), 0.10
            )
            weights[f"{p}.mixer.a_proj.weight"] = bf16((cfg.linear_num_value_heads, h), 0.10)
            weights[f"{p}.mixer.conv1d.weight"] = bf16(
                (cfg.conv_width, 1, cfg.linear_conv_kernel_dim), 0.15
            )
            weights[f"{p}.mixer.A_log"] = rng.uniform(
                -1.5, -0.2, size=(cfg.linear_num_value_heads,)
            ).astype(np.float32).astype(BF16)
            weights[f"{p}.mixer.dt_bias"] = rng.uniform(
                -0.3, 0.3, size=(cfg.linear_num_value_heads,)
            ).astype(np.float32).astype(BF16)
            weights[f"{p}.mixer.norm.weight"] = bf16_ones((cfg.value_width,))
            weights[f"{p}.mixer.out_proj.weight"] = bf16((h, cfg.value_width), 0.08)
        else:
            weights[f"{p}.mixer.up_proj.weight"] = bf16((cfg.intermediate_size, h), 0.10)
            weights[f"{p}.mixer.down_proj.weight"] = bf16((h, cfg.intermediate_size), 0.08)

        if i >= cfg.n_input_layers:
            cp = f"{p}.loop_conditioning"
            weights[f"{cp}.gamma_head.weight"] = bf16((h, cd), 0.06)
            weights[f"{cp}.gamma_head.bias"] = bf16((h,), 0.03)
            weights[f"{cp}.beta_head.weight"] = bf16((h, cd), 0.06)
            weights[f"{cp}.beta_head.bias"] = bf16((h,), 0.03)
            weights[f"{cp}.gate_head.weight"] = bf16((h, cd), 0.06)
            weights[f"{cp}.gate_head.bias"] = bf16((h,), 0.03)
            weights[f"{cp}.down_proj.weight"] = bf16((cfg.loop_adapter_rank, h), 0.08)
            weights[f"{cp}.up_proj.weight"] = bf16((h, cfg.loop_adapter_rank), 0.08)
            weights[f"{cp}.adapter_gate.weight"] = bf16((cfg.loop_adapter_rank, cd), 0.08)
            weights[f"{cp}.adapter_gate.bias"] = bf16((cfg.loop_adapter_rank,), 0.04)

    (directory / "config.json").write_text(json.dumps(config_dict, indent=2), encoding="utf-8")
    (directory / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")
    save_file(weights, str(directory / "model.safetensors"))
    return cfg, weights
