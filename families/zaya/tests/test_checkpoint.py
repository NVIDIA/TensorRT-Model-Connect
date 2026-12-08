# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Zaya safetensors header verification and tensor inventory."""

import numpy as np
import pytest
from safetensors.numpy import save_file

from ..checkpoint import BF16, Checkpoint, expected_tensors
from ..config import parse_config


def _tiny_config(**overrides):
    raw = {
        "model_type": "zaya",
        "architectures": ["ZayaForCausalLM"],
        "vocab_size": 256,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "moe_intermediate_size": 8,
        "num_experts": 4,
        "num_experts_per_tok": 1,
        "router_hidden_size": 8,
        "cca_time0": 2,
        "cca_time1": 2,
        "layer_types": ["hybrid", "hybrid"],
        "sliding_window": None,
        "bos_token_id": 2,
        "eos_token_id": 3,
        "pad_token_id": 0,
    }
    raw.update(overrides)
    return parse_config(raw)


def test_zaya1_8b_expected_tensor_count_matches_published_checkpoint():
    cfg = parse_config({"model_type": "zaya", "architectures": ["ZayaForCausalLM"]})
    shapes = expected_tensors(cfg)
    assert len(shapes) == 1283
    assert "model.layers.0.mlp.gate.router_states_scale" not in shapes
    assert shapes["model.layers.1.mlp.gate.router_states_scale"] == (256,)
    assert shapes["model.layers.0.self_attn.qkv_proj.conv_qk_grouped.weight"] == (1280, 128, 2)
    assert shapes["model.layers.0.mlp.experts.gate_up_proj"] == (16, 4096, 2048)


def test_checkpoint_validates_headers_and_rejects_mismatches(tmp_path):
    cfg = _tiny_config()
    shapes = expected_tensors(cfg)
    tensors = {name: np.zeros(shape, dtype=BF16) for name, shape in shapes.items()}
    tensors["model.norm.weight"] = np.linspace(0.5, 4.25, 16, dtype=np.float32).astype(BF16)
    save_file(tensors, tmp_path / "model.safetensors")

    ckpt = Checkpoint(tmp_path, cfg)
    norm = ckpt.tensor("model.norm.weight")
    assert norm.shape == (16,)
    assert norm.dtype == BF16
    np.testing.assert_array_equal(norm, tensors["model.norm.weight"])

    # Reject FP32 tensor where BF16 is required.
    bad_dtype = dict(tensors)
    bad_dtype["model.norm.weight"] = np.zeros((16,), dtype=np.float32)
    save_file(bad_dtype, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="BF16"):
        Checkpoint(tmp_path, cfg)

    # Reject wrong shape.
    bad_shape = dict(tensors)
    bad_shape["model.norm.weight"] = np.zeros((32,), dtype=BF16)
    save_file(bad_shape, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="shape"):
        Checkpoint(tmp_path, cfg)

    # Reject missing tensor.
    missing = dict(tensors)
    missing.pop("model.norm.weight")
    save_file(missing, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing tensors"):
        Checkpoint(tmp_path, cfg)

    # Reject unexpected extra tensor.
    extra = dict(tensors)
    extra["model.unexpected.weight"] = np.zeros((16,), dtype=BF16)
    save_file(extra, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unexpected"):
        Checkpoint(tmp_path, cfg)


def test_reference_rejects_shard_path_traversal(tmp_path):
    import json

    pytest.importorskip("torch")
    from .reference import ZayaReference

    ref_dir = tmp_path / "bad_ref"
    ref_dir.mkdir()
    (ref_dir / "config.json").write_text(
        json.dumps({"model_type": "zaya", "architectures": ["ZayaForCausalLM"]}),
        encoding="utf-8",
    )
    (ref_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.norm.weight": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid safetensors shard"):
        ZayaReference(ref_dir, "cpu")
