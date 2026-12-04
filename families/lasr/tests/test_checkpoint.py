# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint inventory and safetensors header-validation tests for LASR CTC."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.lasr import config as cfg_mod
from families.lasr.checkpoint import Checkpoint, inventory


def _tiny_cfg(tmp_path: Path, *, attention_bias: bool = False, convolution_bias: bool = False) -> cfg_mod.LasrConfig:
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "lasr_ctc",
        "vocab_size": 16,
        "pad_token_id": 0,
        "encoder_config": {
            "model_type": "lasr_encoder",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "conv_kernel_size": 4,
            "subsampling_conv_channels": 8,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "num_mel_bins": 8,
            "max_position_embeddings": 64,
            "attention_bias": attention_bias,
            "convolution_bias": convolution_bias,
        },
    }), encoding="utf-8")
    (tmp_path / "processor_config.json").write_text(json.dumps({
        "feature_extractor": {
            "feature_extractor_type": "LasrFeatureExtractor",
            "feature_size": 8,
            "sampling_rate": 16000,
            "n_fft": 64,
            "win_length": 32,
            "hop_length": 16,
        },
    }), encoding="utf-8")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LasrTokenizer",
        "pad_token": "<epsilon>",
    }), encoding="utf-8")
    return cfg_mod.resolve(tmp_path, {"<epsilon>": 0})


def _make_tensors(cfg: cfg_mod.LasrConfig) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}
    for name, shape in inventory(cfg).items():
        if name.endswith("num_batches_tracked"):
            tensors[name] = np.array(0, dtype=np.int64)
        else:
            tensors[name] = np.zeros(shape, dtype=np.float32)
    return tensors


def test_valid_checkpoint_loads_fp32_and_bf16_and_rejects_counter(tmp_path: Path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file as save_torch

    cfg = _tiny_cfg(tmp_path)
    save_file(_make_tensors(cfg), str(tmp_path / "model.safetensors"))
    with Checkpoint(tmp_path, cfg) as ckpt:
        w = ckpt.tensor("ctc_head.weight")
        assert w.shape == (16, 16, 1) and w.dtype == np.float32
        with pytest.raises(KeyError, match="never reads"):
            ckpt.tensor("encoder.layers.0.conv.norm.num_batches_tracked")

    # BF16 safetensors read path must work across all supported safetensors versions (>=0.4).
    bf16_dir = tmp_path / "bf16"
    bf16_dir.mkdir()
    bf16_cfg = _tiny_cfg(bf16_dir)
    bf16_tensors = {}
    for name, arr in _make_tensors(bf16_cfg).items():
        if name.endswith("num_batches_tracked"):
            bf16_tensors[name] = torch.tensor(0, dtype=torch.int64)
        elif name == "ctc_head.bias":
            bf16_tensors[name] = torch.full(arr.shape, 1.5, dtype=torch.bfloat16)
        else:
            bf16_tensors[name] = torch.zeros(arr.shape, dtype=torch.bfloat16)
    save_torch(bf16_tensors, str(bf16_dir / "model.safetensors"))
    with Checkpoint(bf16_dir, bf16_cfg) as ckpt:
        b = ckpt.tensor("ctc_head.bias")
        assert b.dtype == np.float32 and b.shape == (16,)
        assert np.allclose(b, 1.5, atol=0.0)


def test_missing_extra_shape_dtype_and_nonfinite_rejected(tmp_path: Path):
    cfg = _tiny_cfg(tmp_path)
    base = _make_tensors(cfg)

    missing = dict(base)
    del missing["ctc_head.bias"]
    save_file(missing, str(tmp_path / "model.safetensors"))
    with pytest.raises(NotImplementedError, match="missing"):
        Checkpoint(tmp_path, cfg)

    extra = dict(base)
    extra["unexpected.weight"] = np.zeros((1,), dtype=np.float32)
    save_file(extra, str(tmp_path / "model.safetensors"))
    with pytest.raises(NotImplementedError, match="unexpected"):
        Checkpoint(tmp_path, cfg)

    bad_shape = dict(base)
    bad_shape["ctc_head.bias"] = np.zeros((15,), dtype=np.float32)
    save_file(bad_shape, str(tmp_path / "model.safetensors"))
    with pytest.raises(NotImplementedError, match="has shape"):
        Checkpoint(tmp_path, cfg)

    bad_dtype = dict(base)
    bad_dtype["ctc_head.bias"] = np.zeros((16,), dtype=np.int32)
    save_file(bad_dtype, str(tmp_path / "model.safetensors"))
    with pytest.raises(NotImplementedError, match="is I32"):
        Checkpoint(tmp_path, cfg)

    nan_tensor = dict(base)
    nan_tensor["ctc_head.bias"] = np.full((16,), np.nan, dtype=np.float32)
    save_file(nan_tensor, str(tmp_path / "model.safetensors"))
    with Checkpoint(tmp_path, cfg) as ckpt, pytest.raises(ValueError, match="non-finite"):
        ckpt.tensor("ctc_head.bias")
