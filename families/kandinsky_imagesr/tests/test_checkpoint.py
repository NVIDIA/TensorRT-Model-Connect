# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Kandinsky ImageSR 2.0 checkpoint config, safetensors, and RoPE."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from families.kandinsky_imagesr.checkpoint import (
    SafetensorsStore,
    expected_transformer_tensors,
    expected_vae_tensors,
    parse_pipeline_config,
)
from families.kandinsky_imagesr.transformer_builder import compute_rope_cos_sin, dit_chunk_ranges


_FULL_BAKED_TIMESTEPS = [
    0.005,
    0.015,
    0.025,
    0.035,
    0.05,
    0.07,
    0.086,
    0.1,
    0.118,
    0.134,
    0.15,
    0.17,
    0.18,
    0.1885,
    0.207,
    0.21,
    0.2255,
    0.244,
    0.27,
    0.278,
    0.3,
    0.312,
    0.346,
    0.38,
]


def _write_tiny_checkpoint(root: Path) -> Path:
    (root / "transformer").mkdir(parents=True)
    (root / "vae").mkdir(parents=True)
    model_index = {
        "_class_name": "KandinskyImageSRPipeline",
        "transformer": ["kandinsky_image_sr", "KandinskyImageSRBakedTransformer3DModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "upscale_factors": [1, 2, 4],
        "one_step_t_by_factor": {"1": 0.05, "2": 0.15, "4": 0.244},
        "tile_size": 32,
        "overlap": 0.25,
        "scale_factor": [1.0, 2.0, 2.0],
    }
    t_cfg = {
        "_class_name": "KandinskyImageSRBakedTransformer3DModel",
        "in_visual_dim": 4,
        "out_visual_dim": 4,
        "time_dim": 8,
        "patch_size": [1, 2, 2],
        "model_dim": 16,
        "ff_dim": 32,
        "num_visual_blocks": 2,
        "axes_dims": [4, 6, 6],
        "visual_cond": False,
        "attention_type": "regular",
        "baked_timesteps": list(_FULL_BAKED_TIMESTEPS),
        "baked_latent_size": 4,
        "baked_visual_modulation": True,
    }
    v_cfg = {
        "_class_name": "AutoencoderKL",
        "in_channels": 3,
        "out_channels": 3,
        "latent_channels": 4,
        "block_out_channels": [4, 4, 8, 8],
        "layers_per_block": 1,
        "norm_num_groups": 4,
        "act_fn": "silu",
        "scaling_factor": 0.3611,
        "down_block_types": ["DownEncoderBlock2D"] * 4,
        "up_block_types": ["UpDecoderBlock2D"] * 4,
        "mid_block_add_attention": True,
        "use_quant_conv": False,
        "use_post_quant_conv": False,
    }
    (root / "model_index.json").write_text(json.dumps(model_index), encoding="utf-8")
    (root / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    (root / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")
    return root


def test_parse_valid_checkpoint_and_rope(tmp_path: Path) -> None:
    ckpt = _write_tiny_checkpoint(tmp_path)
    cfg = parse_pipeline_config(ckpt)
    assert cfg.tile_size == 32
    assert cfg.transformer.head_dim == 16
    assert cfg.transformer.num_heads == 1
    assert cfg.transformer.seq_len == 4

    cos, sin = compute_rope_cos_sin(cfg)
    assert cos.shape == (1, 4, 1, 8)
    assert sin.shape == (1, 4, 1, 8)
    assert np.allclose(cos * cos + sin * sin, 1.0, atol=1e-6)
    # Time axis pos=0 -> cos=1, sin=0 for the first 2 frequency pairs.
    assert np.allclose(cos[..., :2], 1.0, atol=1e-6)
    assert np.allclose(sin[..., :2], 0.0, atol=1e-6)
    # Spatial axes: grid=(2, 2), axes_dims=(4, 6, 6), scale_factor=(1.0, 2.0, 2.0).
    # First spatial frequency has freq=1.0, so pos=1 gives angle=1.0/2.0=0.5.
    expected_cos = float(np.cos(np.float32(0.5)))
    expected_sin = float(np.sin(np.float32(0.5)))
    assert np.isclose(cos[0, 2, 0, 2], expected_cos, atol=1e-6)
    assert np.isclose(sin[0, 2, 0, 2], expected_sin, atol=1e-6)
    assert np.isclose(cos[0, 1, 0, 5], expected_cos, atol=1e-6)
    assert np.isclose(sin[0, 1, 0, 5], expected_sin, atol=1e-6)

    assert dit_chunk_ranges(50, 10) == [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50)]
    assert dit_chunk_ranges(2, 10) == [(0, 2)]


def test_reject_duplicate_json_keys_and_unbaked_default_t(tmp_path: Path) -> None:
    ckpt = _write_tiny_checkpoint(tmp_path)
    (ckpt / "model_index.json").write_text(
        '{"_class_name":"a","_class_name":"b"}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse_pipeline_config(ckpt)

    ckpt2 = _write_tiny_checkpoint(tmp_path / "c2")
    idx = json.loads((ckpt2 / "model_index.json").read_text(encoding="utf-8"))
    idx["one_step_t_by_factor"]["4"] = 0.5
    (ckpt2 / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ValueError, match="not present in baked_timesteps"):
        parse_pipeline_config(ckpt2)


def test_safetensors_store_validates_shapes_and_unexpected_keys(tmp_path: Path) -> None:
    ckpt = _write_tiny_checkpoint(tmp_path)
    cfg = parse_pipeline_config(ckpt)

    vae_exp = expected_vae_tensors(cfg.vae)
    vae_tensors = {k: np.zeros(shape, dtype=np.float32) for k, shape in vae_exp.items()}
    save_file(vae_tensors, str(ckpt / "vae" / "model.safetensors"))
    store = SafetensorsStore(ckpt / "vae", vae_exp)
    assert store.read_f32("encoder.conv_in.weight").shape == (4, 3, 3, 3)

    bad_vae_dir = tmp_path / "vae_bad_shape"
    bad_vae_dir.mkdir()
    bad_vae_tensors = dict(vae_tensors)
    bad_vae_tensors["encoder.conv_in.weight"] = np.zeros((4, 3, 1, 1), dtype=np.float32)
    save_file(bad_vae_tensors, str(bad_vae_dir / "model.safetensors"))
    with pytest.raises(ValueError, match="Shape mismatch"):
        SafetensorsStore(bad_vae_dir, vae_exp)

    dit_exp = expected_transformer_tensors(cfg.transformer)
    dit_tensors = {k: np.zeros(shape, dtype=np.float32) for k, shape in dit_exp.items()}
    dit_tensors["extra.unexpected"] = np.zeros((1,), dtype=np.float32)
    save_file(dit_tensors, str(ckpt / "transformer" / "model.safetensors"))
    with pytest.raises(ValueError, match="Unexpected tensors"):
        SafetensorsStore(ckpt / "transformer", dit_exp)


def test_omitted_optional_model_index_fields_use_pinned_defaults(tmp_path: Path) -> None:
    ckpt = _write_tiny_checkpoint(tmp_path / "defaults")
    idx = json.loads((ckpt / "model_index.json").read_text(encoding="utf-8"))
    del idx["overlap"]
    del idx["scale_factor"]
    del idx["one_step_t_by_factor"]
    (ckpt / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
    cfg = parse_pipeline_config(ckpt)
    assert cfg.overlap == 0.25
    assert cfg.scale_factor == (1.0, 1.0, 1.0)
    assert cfg.one_step_t_by_factor == {1: 0.05, 2: 0.15, 4: 0.244}

    for default_t_map in (None, {}):
        idx_map = dict(idx)
        idx_map["one_step_t_by_factor"] = default_t_map
        (ckpt / "model_index.json").write_text(json.dumps(idx_map), encoding="utf-8")
        cfg_map = parse_pipeline_config(ckpt)
        assert cfg_map.one_step_t_by_factor == {1: 0.05, 2: 0.15, 4: 0.244}

    for invalid_t_map in ([], "bad", 123, True):
        idx_bad = dict(idx)
        idx_bad["one_step_t_by_factor"] = invalid_t_map
        (ckpt / "model_index.json").write_text(json.dumps(idx_bad), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON object"):
            parse_pipeline_config(ckpt)

    idx["overlap"] = None
    (ckpt / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ValueError, match="finite number"):
        parse_pipeline_config(ckpt)


def test_reject_unicode_zero_keys_fp32_scale_overflow_and_loader_limits(tmp_path: Path) -> None:
    ckpt_uni = _write_tiny_checkpoint(tmp_path / "unicode")
    idx = json.loads((ckpt_uni / "model_index.json").read_text(encoding="utf-8"))
    idx["one_step_t_by_factor"]["\u0661"] = 0.05
    (ckpt_uni / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical ASCII decimal"):
        parse_pipeline_config(ckpt_uni)

    ckpt_zero = _write_tiny_checkpoint(tmp_path / "zero")
    idx = json.loads((ckpt_zero / "model_index.json").read_text(encoding="utf-8"))
    idx["one_step_t_by_factor"]["0"] = 0.05
    (ckpt_zero / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ValueError, match="must lie in"):
        parse_pipeline_config(ckpt_zero)

    ckpt_scale = _write_tiny_checkpoint(tmp_path / "scale_ovf")
    idx = json.loads((ckpt_scale / "model_index.json").read_text(encoding="utf-8"))
    idx["scale_factor"] = [1.0, 1e39, 1.0]
    (ckpt_scale / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
    with pytest.raises(ValueError, match="overflows or underflows float32"):
        parse_pipeline_config(ckpt_scale)

    ckpt_blocks = _write_tiny_checkpoint(tmp_path / "blocks")
    t_cfg = json.loads((ckpt_blocks / "transformer" / "config.json").read_text(encoding="utf-8"))
    t_cfg["num_visual_blocks"] = 1000
    (ckpt_blocks / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds limit"):
        parse_pipeline_config(ckpt_blocks)

    ckpt_preset = _write_tiny_checkpoint(tmp_path / "preset")
    t_cfg = json.loads((ckpt_preset / "transformer" / "config.json").read_text(encoding="utf-8"))
    t_cfg["baked_timesteps"] = [0.05, 0.15, 0.244]
    (ckpt_preset / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Advertised creativity preset"):
        parse_pipeline_config(ckpt_preset)


def test_vae_depth_bounds_scaling_and_upstream_defaults(tmp_path: Path) -> None:
    # Wrong VAE depth (not 4 stages / 8x downsampling) rejected.
    ckpt_depth = _write_tiny_checkpoint(tmp_path / "vae_depth")
    v_cfg = json.loads((ckpt_depth / "vae" / "config.json").read_text(encoding="utf-8"))
    v_cfg["block_out_channels"] = [4, 8]
    v_cfg["down_block_types"] = ["DownEncoderBlock2D", "DownEncoderBlock2D"]
    v_cfg["up_block_types"] = ["UpDecoderBlock2D", "UpDecoderBlock2D"]
    (ckpt_depth / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="length 4"):
        parse_pipeline_config(ckpt_depth)

    # Excessive layers_per_block and block_out_channels rejected before schema generation.
    ckpt_layers = _write_tiny_checkpoint(tmp_path / "vae_layers")
    v_cfg = json.loads((ckpt_layers / "vae" / "config.json").read_text(encoding="utf-8"))
    v_cfg["layers_per_block"] = 100000
    (ckpt_layers / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="layers_per_block"):
        parse_pipeline_config(ckpt_layers)

    ckpt_ch = _write_tiny_checkpoint(tmp_path / "vae_ch")
    v_cfg = json.loads((ckpt_ch / "vae" / "config.json").read_text(encoding="utf-8"))
    v_cfg["block_out_channels"] = [4, 4, 8, 4096]
    (ckpt_ch / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="block_out_channels"):
        parse_pipeline_config(ckpt_ch)

    # FP32 scaling_factor overflow/underflow rejected.
    for tag, bad_sf in (("sf_small", 1e-40), ("sf_large", 1e40)):
        ckpt_sf = _write_tiny_checkpoint(tmp_path / tag)
        v_cfg = json.loads((ckpt_sf / "vae" / "config.json").read_text(encoding="utf-8"))
        v_cfg["scaling_factor"] = bad_sf
        (ckpt_sf / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")
        with pytest.raises(ValueError, match="overflows or underflows float32"):
            parse_pipeline_config(ckpt_sf)

    # Omitted attention_type and visual_cond default to "regular" and False,
    # while explicit null and unsupported values are still rejected.
    ckpt_def = _write_tiny_checkpoint(tmp_path / "t_defaults")
    t_cfg = json.loads((ckpt_def / "transformer" / "config.json").read_text(encoding="utf-8"))
    del t_cfg["attention_type"]
    del t_cfg["visual_cond"]
    (ckpt_def / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    cfg = parse_pipeline_config(ckpt_def)
    assert cfg.transformer.attention_type == "regular"
    assert cfg.transformer.visual_cond is False

    t_cfg["attention_type"] = None
    (ckpt_def / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="string"):
        parse_pipeline_config(ckpt_def)

    t_cfg["attention_type"] = "regular"
    t_cfg["visual_cond"] = None
    (ckpt_def / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        parse_pipeline_config(ckpt_def)

    t_cfg["attention_type"] = "nabla"
    t_cfg["visual_cond"] = False
    (ckpt_def / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="attention_type='regular'"):
        parse_pipeline_config(ckpt_def)

    t_cfg["attention_type"] = "regular"
    t_cfg["visual_cond"] = True
    (ckpt_def / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="visual_cond=True"):
        parse_pipeline_config(ckpt_def)

    # Timestep map omitting "1" fills default 0.05 when factor 1 is declared.
    ckpt_x1 = _write_tiny_checkpoint(tmp_path / "missing_x1")
    idx = json.loads((ckpt_x1 / "model_index.json").read_text(encoding="utf-8"))
    del idx["one_step_t_by_factor"]["1"]
    (ckpt_x1 / "model_index.json").write_text(json.dumps(idx), encoding="utf-8")
    cfg_x1 = parse_pipeline_config(ckpt_x1)
    assert cfg_x1.one_step_t_by_factor[1] == 0.05

    t_cfg_x1 = json.loads((ckpt_x1 / "transformer" / "config.json").read_text(encoding="utf-8"))
    t_cfg_x1["baked_timesteps"] = [v for v in _FULL_BAKED_TIMESTEPS if v != 0.05]
    (ckpt_x1 / "transformer" / "config.json").write_text(json.dumps(t_cfg_x1), encoding="utf-8")
    with pytest.raises(ValueError, match="Default x1 timestep"):
        parse_pipeline_config(ckpt_x1)

    # Omitted VAE mid_block_add_attention defaults to True, while explicit null is rejected.
    ckpt_vae = _write_tiny_checkpoint(tmp_path / "vae_mid_attn")
    v_cfg = json.loads((ckpt_vae / "vae" / "config.json").read_text(encoding="utf-8"))
    del v_cfg["mid_block_add_attention"]
    (ckpt_vae / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")
    assert parse_pipeline_config(ckpt_vae).vae.mid_block_add_attention is True

    v_cfg["mid_block_add_attention"] = None
    (ckpt_vae / "vae" / "config.json").write_text(json.dumps(v_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="mid_block_add_attention"):
        parse_pipeline_config(ckpt_vae)

    # Transformer time_dim and ff_dim upper bounds.
    ckpt_dims = _write_tiny_checkpoint(tmp_path / "dims_bound")
    t_dims = json.loads((ckpt_dims / "transformer" / "config.json").read_text(encoding="utf-8"))
    t_dims["time_dim"] = 8193
    (ckpt_dims / "transformer" / "config.json").write_text(json.dumps(t_dims), encoding="utf-8")
    with pytest.raises(ValueError, match="time_dim"):
        parse_pipeline_config(ckpt_dims)

    t_dims["time_dim"] = 16
    t_dims["ff_dim"] = 65537
    (ckpt_dims / "transformer" / "config.json").write_text(json.dumps(t_dims), encoding="utf-8")
    with pytest.raises(ValueError, match="ff_dim"):
        parse_pipeline_config(ckpt_dims)

    # VAE mid-block attention score tensor bound: 1024px (128x128 latent -> 1 GiB) passes,
    # 1040px (130x130 latent > 1 GiB) is rejected with attention enabled, and 2048px passes
    # when mid_block_add_attention is False.
    ckpt_attn = _write_tiny_checkpoint(tmp_path / "vae_attn_bound")
    idx_attn = json.loads((ckpt_attn / "model_index.json").read_text(encoding="utf-8"))
    t_attn = json.loads((ckpt_attn / "transformer" / "config.json").read_text(encoding="utf-8"))
    v_attn = json.loads((ckpt_attn / "vae" / "config.json").read_text(encoding="utf-8"))
    idx_attn["tile_size"] = 1024
    t_attn["baked_latent_size"] = 128
    v_attn["mid_block_add_attention"] = True
    (ckpt_attn / "model_index.json").write_text(json.dumps(idx_attn), encoding="utf-8")
    (ckpt_attn / "transformer" / "config.json").write_text(json.dumps(t_attn), encoding="utf-8")
    (ckpt_attn / "vae" / "config.json").write_text(json.dumps(v_attn), encoding="utf-8")
    assert parse_pipeline_config(ckpt_attn).tile_size == 1024

    idx_attn["tile_size"] = 1040
    t_attn["baked_latent_size"] = 130
    (ckpt_attn / "model_index.json").write_text(json.dumps(idx_attn), encoding="utf-8")
    (ckpt_attn / "transformer" / "config.json").write_text(json.dumps(t_attn), encoding="utf-8")
    with pytest.raises(ValueError, match="mid-block attention score tensor"):
        parse_pipeline_config(ckpt_attn)

    idx_attn["tile_size"] = 2048
    t_attn["baked_latent_size"] = 256
    v_attn["mid_block_add_attention"] = False
    (ckpt_attn / "model_index.json").write_text(json.dumps(idx_attn), encoding="utf-8")
    (ckpt_attn / "transformer" / "config.json").write_text(json.dumps(t_attn), encoding="utf-8")
    (ckpt_attn / "vae" / "config.json").write_text(json.dumps(v_attn), encoding="utf-8")
    assert parse_pipeline_config(ckpt_attn).tile_size == 2048
