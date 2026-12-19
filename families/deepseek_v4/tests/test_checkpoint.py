# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint header validation tests for raw MXFP4/FP8 and HF BF16 DeepSeek-V4 layouts."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from families.deepseek_v4.checkpoint import BF16, DeepseekV4Checkpoint
from families.deepseek_v4.config import load_config


def _tiny_config(*, quantized: bool) -> dict:
    cfg = {
        "model_type": "deepseek_v4",
        "architectures": ["DeepseekV4ForCausalLM"],
        "vocab_size": 32,
        "hidden_size": 128,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "q_lora_rank": 128,
        "qk_rope_head_dim": 16,
        "o_groups": 2,
        "o_lora_rank": 128,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0,
        "sliding_window": 4,
        "index_n_heads": 4,
        "index_head_dim": 32,
        "index_topk": 2,
        "hc_mult": 2,
        "hc_sinkhorn_iters": 4,
        "hc_eps": 1e-6,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 64,
        "rope_theta": 10000.0,
        "compress_rope_theta": 160000.0,
        "layer_types": [
            "sliding_attention",
            "compressed_sparse_attention",
            "heavily_compressed_attention",
        ],
        "compress_rates": {
            "compressed_sparse_attention": 2,
            "heavily_compressed_attention": 4,
        },
        "mlp_layer_types": ["hash_moe", "moe", "moe"],
        "tie_word_embeddings": False,
    }
    if quantized:
        cfg["expert_dtype"] = "fp4"
        cfg["quantization_config"] = {
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "quant_method": "fp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [128, 128],
        }
    return cfg


def _write_raw_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    header: dict[str, dict] = {}
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        chunks.append(payload)
        offset += len(payload)
    hdr_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in chunks:
            f.write(chunk)


def _zeros(dtype: str, shape: tuple[int, ...], fill_byte: int = 0) -> tuple[str, tuple[int, ...], bytes]:
    bpe = {"F32": 4, "BF16": 2, "I64": 8, "I8": 1, "F8_E4M3": 1, "F8_E8M0": 1}[dtype]
    size = int(np.prod(shape)) * bpe
    return dtype, shape, bytes([fill_byte]) * size


def _build_raw_quantized_tensors(cfg: dict, *, bad_scale: bool = False) -> dict:
    h, d, q = cfg["hidden_size"], cfg["head_dim"], cfg["q_lora_rank"]
    hc, mix_hc = cfg["hc_mult"], (2 + cfg["hc_mult"]) * cfg["hc_mult"]
    o_inner = cfg["o_groups"] * cfg["o_lora_rank"]
    o_in = cfg["num_attention_heads"] * d // cfg["o_groups"]
    inter = cfg["moe_intermediate_size"]
    v = cfg["vocab_size"]
    e_cnt, top_k = cfg["n_routed_experts"], cfg["num_experts_per_tok"]
    idim, iheads = cfg["index_head_dim"], cfg["index_n_heads"]

    t: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "embed.weight": _zeros("BF16", (v, h)),
        "head.weight": _zeros("BF16", (v, h)),
        "norm.weight": _zeros("BF16", (h,)),
        "hc_head_fn": _zeros("F32", (hc, hc * h)),
        "hc_head_base": _zeros("F32", (hc,)),
        "hc_head_scale": _zeros("F32", (1,)),
        # Off-path MTP tensor must be ignored without error.
        "mtp.0.norm.weight": _zeros("BF16", (h,)),
    }

    def add_fp8(stem: str, out_d: int, in_d: int) -> None:
        t[f"{stem}.weight"] = _zeros("F8_E4M3", (out_d, in_d))
        t[f"{stem}.scale"] = _zeros("F8_E8M0", ((out_d + 127) // 128, (in_d + 127) // 128), 127)

    for layer in range(cfg["num_hidden_layers"]):
        p = f"layers.{layer}"
        t[f"{p}.attn_norm.weight"] = _zeros("BF16", (h,))
        t[f"{p}.ffn_norm.weight"] = _zeros("BF16", (h,))
        for tag in ("attn", "ffn"):
            t[f"{p}.hc_{tag}_fn"] = _zeros("F32", (mix_hc, hc * h))
            t[f"{p}.hc_{tag}_base"] = _zeros("F32", (mix_hc,))
            t[f"{p}.hc_{tag}_scale"] = _zeros("F32", (3,))
        t[f"{p}.attn.attn_sink"] = _zeros("F32", (cfg["num_attention_heads"],))
        t[f"{p}.attn.q_norm.weight"] = _zeros("BF16", (q,))
        t[f"{p}.attn.kv_norm.weight"] = _zeros("BF16", (d,))
        add_fp8(f"{p}.attn.wq_a", q, h)
        add_fp8(f"{p}.attn.wq_b", cfg["num_attention_heads"] * d, q)
        add_fp8(f"{p}.attn.wkv", d, h)
        add_fp8(f"{p}.attn.wo_a", o_inner, o_in)
        add_fp8(f"{p}.attn.wo_b", h, o_inner)
        kind = cfg["layer_types"][layer]
        if kind == "compressed_sparse_attention":
            r = cfg["compress_rates"][kind]
            t[f"{p}.attn.compressor.ape"] = _zeros("F32", (r, 2 * d))
            t[f"{p}.attn.compressor.norm.weight"] = _zeros("BF16", (d,))
            t[f"{p}.attn.compressor.wkv.weight"] = _zeros("BF16", (2 * d, h))
            t[f"{p}.attn.compressor.wgate.weight"] = _zeros("BF16", (2 * d, h))
            t[f"{p}.attn.indexer.compressor.ape"] = _zeros("F32", (r, 2 * idim))
            t[f"{p}.attn.indexer.compressor.norm.weight"] = _zeros("BF16", (idim,))
            t[f"{p}.attn.indexer.compressor.wkv.weight"] = _zeros("BF16", (2 * idim, h))
            t[f"{p}.attn.indexer.compressor.wgate.weight"] = _zeros("BF16", (2 * idim, h))
            t[f"{p}.attn.indexer.weights_proj.weight"] = _zeros("BF16", (iheads, h))
            add_fp8(f"{p}.attn.indexer.wq_b", iheads * idim, q)
        elif kind == "heavily_compressed_attention":
            r = cfg["compress_rates"][kind]
            t[f"{p}.attn.compressor.ape"] = _zeros("F32", (r, d))
            t[f"{p}.attn.compressor.norm.weight"] = _zeros("BF16", (d,))
            t[f"{p}.attn.compressor.wkv.weight"] = _zeros("BF16", (d, h))
            t[f"{p}.attn.compressor.wgate.weight"] = _zeros("BF16", (d, h))
        t[f"{p}.ffn.gate.weight"] = _zeros("BF16", (e_cnt, h))
        if cfg["mlp_layer_types"][layer] == "hash_moe":
            t[f"{p}.ffn.gate.tid2eid"] = _zeros("I64", (v, top_k))
        else:
            t[f"{p}.ffn.gate.bias"] = _zeros("F32", (e_cnt,))
        add_fp8(f"{p}.ffn.shared_experts.w1", inter, h)
        add_fp8(f"{p}.ffn.shared_experts.w2", h, inter)
        add_fp8(f"{p}.ffn.shared_experts.w3", inter, h)
        scale_fill = 0xFF if bad_scale else 127
        for e in range(e_cnt):
            ep = f"{p}.ffn.experts.{e}"
            t[f"{ep}.w1.weight"] = _zeros("I8", (inter, h // 2))
            t[f"{ep}.w1.scale"] = _zeros("F8_E8M0", (inter, h // 32), scale_fill)
            t[f"{ep}.w2.weight"] = _zeros("I8", (h, inter // 2))
            t[f"{ep}.w2.scale"] = _zeros("F8_E8M0", (h, inter // 32), 127)
            t[f"{ep}.w3.weight"] = _zeros("I8", (inter, h // 2))
            t[f"{ep}.w3.scale"] = _zeros("F8_E8M0", (inter, h // 32), 127)
    return t


def test_raw_quantized_checkpoint_validates_and_loads_packed(tmp_path: Path) -> None:
    raw = _tiny_config(quantized=True)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    _write_raw_safetensors(tmp_path / "model.safetensors", _build_raw_quantized_tensors(raw))

    cfg = load_config(tmp_path)
    with DeepseekV4Checkpoint(tmp_path, cfg) as ckpt:
        assert ckpt.raw_layout is True
        w1, w3, w2 = ckpt.get_routed_experts(0)
        assert w1.packed.shape == (4, 128, 64) and w1.scale.shape == (4, 128, 4)
        assert w2.packed.shape == (4, 128, 64) and w3.packed.shape == (4, 128, 64)
        tid = ckpt.get_tid2eid(0)
        assert tid.dtype == np.int32 and tid.shape == (32, 2)
        embed = ckpt.get_bf16("embed.weight", "model.embed_tokens.weight")
        assert embed.dtype == BF16 and embed.shape == (32, 128)


def test_rejects_missing_tensor_and_nan_scale(tmp_path: Path) -> None:
    raw = _tiny_config(quantized=True)
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    tensors = _build_raw_quantized_tensors(raw)
    tensors.pop("layers.1.attn.indexer.wq_b.scale")
    _write_raw_safetensors(tmp_path / "model.safetensors", tensors)
    cfg = load_config(tmp_path)
    with pytest.raises(ValueError, match="Missing DeepSeek-V4 checkpoint tensor"):
        DeepseekV4Checkpoint(tmp_path, cfg)

    bad_dir = tmp_path / "bad_scale"
    bad_dir.mkdir()
    (bad_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    _write_raw_safetensors(
        bad_dir / "model.safetensors", _build_raw_quantized_tensors(raw, bad_scale=True)
    )
    with DeepseekV4Checkpoint(bad_dir, cfg) as ckpt:
        with pytest.raises(ValueError, match="0xFF"):
            ckpt.get_routed_experts(0)


def test_rejects_malformed_offsets_fp8_nan_and_overflow(tmp_path: Path) -> None:
    raw = _tiny_config(quantized=True)
    # 1. FP8 E4M3 NaN weight (0x7F)
    nan_dir = tmp_path / "fp8_nan"
    nan_dir.mkdir()
    (nan_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    t_nan = _build_raw_quantized_tensors(raw)
    t_nan["layers.0.attn.wq_a.weight"] = _zeros("F8_E4M3", (128, 128), 0x7F)
    _write_raw_safetensors(nan_dir / "model.safetensors", t_nan)
    cfg = load_config(nan_dir)
    with DeepseekV4Checkpoint(nan_dir, cfg) as ckpt_nan:
        with pytest.raises(ValueError, match="FP8 E4M3 NaN"):
            ckpt_nan.get_linear("layers.0.attn.wq_a", "")

    # 2. MXFP4 scale+weight overflowing BF16 (scale byte 254 -> 2^127 * 6.0 > BF16 max)
    ovf_dir = tmp_path / "mxfp4_ovf"
    ovf_dir.mkdir()
    (ovf_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    t_ovf = _build_raw_quantized_tensors(raw)
    t_ovf["layers.0.ffn.experts.0.w1.weight"] = _zeros("I8", (128, 64), 0x77)
    t_ovf["layers.0.ffn.experts.0.w1.scale"] = _zeros("F8_E8M0", (128, 4), 254)
    _write_raw_safetensors(ovf_dir / "model.safetensors", t_ovf)
    with DeepseekV4Checkpoint(ovf_dir, cfg) as ckpt_ovf:
        with pytest.raises(ValueError, match="overflows BF16"):
            ckpt_ovf.get_routed_experts(0)

    # 3. Overlapping / mismatched safetensors data_offsets rejected during header discovery
    ov_dir = tmp_path / "bad_offsets"
    ov_dir.mkdir()
    (ov_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    bad_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
        }
    ).encode("utf-8")
    with (ov_dir / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(bad_hdr)))
        f.write(bad_hdr)
        f.write(b"\x00" * 16)
    with pytest.raises(ValueError, match="Overlapping data_offsets"):
        DeepseekV4Checkpoint(ov_dir, cfg)
