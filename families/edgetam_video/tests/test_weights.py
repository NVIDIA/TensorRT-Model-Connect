# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safetensors header validation and Conv-BatchNorm folding tests for edgetam_video."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.edgetam_video import config as config_module
from families.edgetam_video import weights as weights_module


def _tiny_cfg(tmp_path: Path) -> config_module.EdgeTamVideoFamilyConfig:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "edgetam_video",
                "image_size": 64,
                "num_maskmem": 2,
                "enable_occlusion_spatial_embedding": False,
                "enable_temporal_pos_encoding_for_object_pointers": False,
                "memory_attention_num_layers": 1,
                "memory_attention_mlp_hidden_size": 64,
                "memory_attention_rope_feat_sizes": [4, 4],
                "memory_attention_rope_k_sizes": [2, 2],
                "perceiver_resampler_num_latents": 4,
                "perceiver_resampler_num_latents_2d": 4,
                "perceiver_resampler_num_layers": 1,
                "perceiver_resampler_mlp_intermediate_size": 32,
                "memory_fuser_num_layers": 1,
                "memory_fuser_intermediate_dim": 64,
                "vision_config": {
                    "model_type": "edgetam_vision_model",
                    "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
                },
                "prompt_encoder_config": {
                    "image_size": 64,
                },
                "mask_decoder_config": {
                    "mlp_dim": 64,
                    "iou_head_hidden_dim": 32,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "video_preprocessor_config.json").write_text(
        json.dumps({"size": {"height": 64, "width": 64}}), encoding="utf-8"
    )
    return config_module.load(tmp_path)


def test_header_validation_accepts_exact_and_rejects_mismatches(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    specs = weights_module.expected_tensor_specs(cfg)
    headers = {k: ("I64" if kind == "I64" else "F32", shape) for k, (kind, shape) in specs.items()}
    weights_module.validate_header_metadata(headers, cfg)

    missing = dict(headers)
    missing.pop("no_object_pointer")
    with pytest.raises(ValueError, match="missing"):
        weights_module.validate_header_metadata(missing, cfg)

    extra = dict(headers)
    extra["unexpected.weight"] = ("F32", (1,))
    with pytest.raises(ValueError, match="unexpected"):
        weights_module.validate_header_metadata(extra, cfg)

    bad_shape = dict(headers)
    bad_shape["no_object_pointer"] = ("F32", (2, 256))
    with pytest.raises(ValueError, match="shape"):
        weights_module.validate_header_metadata(bad_shape, cfg)

    bad_dtype = dict(headers)
    bad_dtype["no_object_pointer"] = ("I32", (1, 256))
    with pytest.raises(ValueError, match="floating-point"):
        weights_module.validate_header_metadata(bad_dtype, cfg)


def test_load_rejects_nonfinite_and_negative_variance(tmp_path: Path) -> None:
    cfg = _tiny_cfg(tmp_path)
    specs = weights_module.expected_tensor_specs(cfg)
    tensors = {}
    for key, (kind, shape) in specs.items():
        if kind == "I64":
            tensors[key] = np.array(0, dtype=np.int64)
        elif key.endswith(".running_var"):
            tensors[key] = np.ones(shape, dtype=np.float32)
        else:
            tensors[key] = np.zeros(shape, dtype=np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    loaded = weights_module.load(tmp_path, cfg)
    assert "no_object_pointer" in loaded

    tensors["no_object_pointer"] = np.full((1, 256), np.nan, dtype=np.float32)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-finite"):
        weights_module.load(tmp_path, cfg)

    tensors["no_object_pointer"] = np.zeros((1, 256), dtype=np.float32)
    # Opposite-sign X/Y weights canceling on diagonal (-1,-1)/(+1,+1) corners still fail on (-5,+5)
    tensors["shared_image_embedding.positional_embedding"] = np.zeros((2, 128), dtype=np.float32)
    opp = np.zeros((2, 128), dtype=np.float32)
    opp[0, 0] = 2.0e37
    opp[1, 0] = -2.0e37
    tensors["prompt_encoder.shared_embedding.positional_embedding"] = opp
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="overflows float32 projection"):
        weights_module.load(tmp_path, cfg)

    tensors["prompt_encoder.shared_embedding.positional_embedding"] = np.zeros(
        (2, 128), dtype=np.float32
    )
    var_key = next(k for k in tensors if k.endswith(".running_var"))
    tensors[var_key] = np.full_like(tensors[var_key], -1.0)
    save_file(tensors, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="non-positive variance"):
        weights_module.load(tmp_path, cfg)


def test_fuse_conv_bn_matches_explicit_affine() -> None:
    rng = np.random.default_rng(42)
    w = rng.standard_normal((8, 3, 3, 3), dtype=np.float32)
    bn_w = rng.uniform(0.5, 2.0, size=(8,)).astype(np.float32)
    bn_b = rng.standard_normal((8,), dtype=np.float32)
    bn_m = rng.standard_normal((8,), dtype=np.float32)
    bn_v = rng.uniform(0.1, 4.0, size=(8,)).astype(np.float32)

    wf, bf = weights_module.fuse_conv_bn(w, bn_w, bn_b, bn_m, bn_v)
    x = rng.standard_normal((3, 3, 3), dtype=np.float32)
    conv_raw = np.einsum("oihw,ihw->o", w.astype(np.float64), x.astype(np.float64))
    ref = bn_b + (conv_raw - bn_m) * (bn_w / np.sqrt(bn_v + 1e-5))
    fused = np.einsum("oihw,ihw->o", wf.astype(np.float64), x.astype(np.float64)) + bf
    np.testing.assert_allclose(fused, ref, rtol=1e-6, atol=1e-6)

    with pytest.raises(ValueError, match="strictly positive"):
        weights_module.fuse_conv_bn(w, bn_w, bn_b, bn_m, np.full((8,), -1.0, dtype=np.float32))


def test_load_bf16_safetensors_without_torch(tmp_path: Path, monkeypatch) -> None:
    import builtins
    import struct

    cfg = _tiny_cfg(tmp_path)
    specs = weights_module.expected_tensor_specs(cfg)
    header: dict[str, object] = {}
    chunks: list[bytes] = []
    offset = 0
    for key, (kind, shape) in specs.items():
        count = int(np.prod(shape)) if shape else 1
        if kind == "I64":
            raw = np.zeros((count,), dtype="<i8").tobytes()
            dtype = "I64"
        else:
            val = (
                1.5
                if key == "no_object_pointer"
                else (1.0 if key.endswith(".running_var") else 0.0)
            )
            u32 = np.full((count,), val, dtype="<f4").view("<u4")
            raw = (u32 >> 16).astype("<u2").tobytes()
            dtype = "BF16"
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)
    )

    real_import = builtins.__import__

    def no_torch_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("torch intentionally blocked")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch_import)
    loaded = weights_module.load(tmp_path, cfg)
    np.testing.assert_allclose(loaded["no_object_pointer"], 1.5, rtol=1e-3)

    # Trailing unreferenced payload bytes must be rejected.
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks) + b"\x00\x00"
    )
    with pytest.raises(ValueError, match="trailing bytes"):
        weights_module.load(tmp_path, cfg)

    # Internal gap between tensor byte spans must be rejected.
    gap_header: dict[str, object] = {}
    gap_chunks: list[bytes] = []
    gap_off = 0
    for idx, (key, (kind, shape)) in enumerate(specs.items()):
        raw = chunks[idx]
        if idx == 1:
            gap_chunks.append(b"\x00\x00\x00\x00")
            gap_off += 4
        gap_header[key] = {
            "dtype": "I64" if kind == "I64" else "BF16",
            "shape": list(shape),
            "data_offsets": [gap_off, gap_off + len(raw)],
        }
        gap_chunks.append(raw)
        gap_off += len(raw)
    gap_hdr_bytes = json.dumps(gap_header).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(gap_hdr_bytes)) + gap_hdr_bytes + b"".join(gap_chunks)
    )
    with pytest.raises(ValueError, match="gap"):
        weights_module.load(tmp_path, cfg)

    # Zero-sized dimensions in either order ([0, 2] and [2, 0]) are accepted on header-only reads,
    # while rank > 8 and huge shapes are rejected without BigInt multiplication.
    zero_hdr = json.dumps(
        {
            "a": {"dtype": "F32", "shape": [0, 2], "data_offsets": [0, 0]},
            "b": {"dtype": "F32", "shape": [2, 0], "data_offsets": [0, 0]},
        }
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(zero_hdr)) + zero_hdr)
    assert weights_module.read_headers(tmp_path) == {"a": ("F32", (0, 2)), "b": ("F32", (2, 0))}

    rank9_hdr = json.dumps(
        {"x": {"dtype": "F32", "shape": [1] * 9, "data_offsets": [0, 4]}}
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(rank9_hdr)) + rank9_hdr + b"\x00\x00\x00\x00"
    )
    with pytest.raises(ValueError, match="malformed safetensors descriptor"):
        weights_module.read_headers(tmp_path)

    huge_hdr = json.dumps(
        {
            "no_object_pointer": {
                "dtype": "F32",
                "shape": [10**30, 10**30, 10**30, 10**30],
                "data_offsets": [0, 4],
            }
        }
    ).encode("utf-8")
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(huge_hdr)) + huge_hdr + b"\x00\x00\x00\x00"
    )
    with pytest.raises(ValueError, match="byte-length mismatch"):
        weights_module.read_headers(tmp_path)
