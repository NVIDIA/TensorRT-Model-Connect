# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for LW-DETR weights validation, BN affine, and bicubic pos-embed."""

import json

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.lw_detr.checkpoint import read_config
from families.lw_detr.weights import (
    batch_norm_affine,
    interpolate_position_embeddings,
    load_weights,
    tensor_shapes,
)


def _tiny_checkpoint(tmp_path):
    cfg = {
        "model_type": "lw_detr",
        "architectures": ["LwDetrForObjectDetection"],
        "projector_scale_factors": [1.0],
        "hidden_expansion": 0.5,
        "c2f_num_blocks": 1,
        "activation_function": "silu",
        "batch_norm_eps": 1e-5,
        "d_model": 16,
        "decoder_layers": 1,
        "decoder_ffn_dim": 32,
        "decoder_self_attention_heads": 4,
        "decoder_cross_attention_heads": 4,
        "decoder_n_points": 2,
        "decoder_activation_function": "relu",
        "attention_bias": True,
        "num_queries": 4,
        "group_detr": 2,
        "id2label": {"0": "N/A", "1": "car"},
        "backbone_config": {
            "model_type": "lw_detr_vit",
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "mlp_ratio": 2,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-6,
            "pretrain_image_size": 32,
            "patch_size": 16,
            "num_channels": 3,
            "qkv_bias": True,
            "use_absolute_position_embeddings": True,
            "num_windows": 4,
            "num_windows_side": 2,
            "window_block_indices": [0],
            "out_indices": [1, 2],
        },
    }
    proc = {
        "image_processor_type": "DeformableDetrImageProcessor",
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "pad_size": None,
        "resample": 2,
        "rescale_factor": 1 / 255,
        "size": {"height": 64, "width": 64},
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "preprocessor_config.json").write_text(json.dumps(proc), encoding="utf-8")
    parsed = read_config(tmp_path)
    shapes, counters = tensor_shapes(parsed)
    tensors = {name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
    for name in counters:
        tensors[name] = np.array(1, dtype=np.int64)
    save_file(tensors, tmp_path / "model.safetensors")
    return parsed, tensors


def test_load_weights_validates_all_groups_and_loads_inference_subset(tmp_path):
    cfg, tensors = _tiny_checkpoint(tmp_path)
    loaded = load_weights(tmp_path, cfg)
    assert "model.enc_output.0.weight" in loaded
    assert "model.enc_output.1.weight" not in loaded
    assert all(arr.dtype == np.float32 for arr in loaded.values())

    # Removing a non-inference group tensor must still fail archive validation
    bad = dict(tensors)
    del bad["model.enc_output.1.weight"]
    save_file(bad, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing="):
        load_weights(tmp_path, cfg)


def test_load_weights_rejects_nonfinite_and_wrong_dtype(tmp_path):
    cfg, tensors = _tiny_checkpoint(tmp_path)
    bad = dict(tensors)
    bad["class_embed.bias"] = np.array([0.0, np.nan], dtype=np.float32)
    save_file(bad, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="non-finite"):
        load_weights(tmp_path, cfg)

    bad_dtype = dict(tensors)
    bad_dtype["class_embed.bias"] = np.zeros(2, dtype=np.float16)
    save_file(bad_dtype, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Expected FP32 tensor"):
        load_weights(tmp_path, cfg)


def test_batch_norm_affine_validation():
    scale, shift = batch_norm_affine(
        np.array([2.0], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        np.array([3.0], dtype=np.float32),
        np.array([4.0], dtype=np.float32),
        eps=0.0,
    )
    assert np.allclose(scale, [1.0])
    assert np.allclose(shift, [-2.0])

    with pytest.raises(ValueError, match="nonnegative"):
        batch_norm_affine(
            np.array([1.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([-1e-4], dtype=np.float32),
            eps=1e-5,
        )


def test_interpolate_position_embeddings_matches_torch_bicubic():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((1, 14 * 14 + 1, 32)).astype(np.float32)
    got = interpolate_position_embeddings(raw, 40, 40)
    ref = torch.nn.functional.interpolate(
        torch.from_numpy(raw[:, 1:, :]).reshape(1, 14, 14, 32).permute(0, 3, 1, 2),
        size=(40, 40),
        mode="bicubic",
        align_corners=False,
    ).numpy()
    assert got.shape == (1, 32, 40, 40)
    assert np.max(np.abs(got - ref)) < 1e-5
