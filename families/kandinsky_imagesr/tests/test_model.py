# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for kandinsky_imagesr build-request validation and runtime config."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from families.kandinsky_imagesr.checkpoint import PipelineConfig, TransformerConfig, VaeConfig
from families.kandinsky_imagesr.model import build, build_runtime_config
from families.kandinsky_imagesr.tests.test_checkpoint import _FULL_BAKED_TIMESTEPS


def _valid_request(**overrides):
    base = {
        "model_dir": Path("/nonexistent"),
        "backend": "trt",
        "task": "images_text_to_image_edit",
        "precision": "bf16",
        "quantization": None,
        "tensor_parallel_size": 1,
        "context_parallel_size": 1,
        "max_batch_size": 1,
        "dynamic_kv_cache": False,
        "fp32_layers": (),
        "video_num_frames": None,
        "mtp_seq_len": None,
        "max_sequence_length": None,
        "image_height": None,
        "image_width": None,
        "verbose": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    ("overrides", "exc_type"),
    [
        ({"backend": "onnx"}, ValueError),
        ({"task": "text_to_image"}, ValueError),
        ({"precision": "fp16"}, NotImplementedError),
        ({"quantization": "fp8"}, NotImplementedError),
        ({"tensor_parallel_size": 2}, NotImplementedError),
        ({"context_parallel_size": 2}, NotImplementedError),
        ({"max_batch_size": 2}, NotImplementedError),
        ({"dynamic_kv_cache": True}, NotImplementedError),
        ({"fp32_layers": (0,)}, NotImplementedError),
        ({"video_num_frames": 16}, ValueError),
        ({"mtp_seq_len": 4}, ValueError),
        ({"max_sequence_length": 16}, ValueError),
    ],
)
def test_build_rejects_unsupported_request_options(overrides, exc_type) -> None:
    with pytest.raises(exc_type):
        build(_valid_request(**overrides), None)


def test_build_runtime_config_schema() -> None:
    cfg = PipelineConfig(
        upscale_factors=(1, 2, 4),
        one_step_t_by_factor={1: 0.05, 2: 0.15, 4: 0.244},
        tile_size=1024,
        overlap=0.25,
        scale_factor=(1.0, 2.0, 2.0),
        transformer=TransformerConfig(
            in_visual_dim=16,
            out_visual_dim=16,
            time_dim=512,
            patch_size=(1, 2, 2),
            model_dim=2560,
            ff_dim=10240,
            num_visual_blocks=50,
            axes_dims=(16, 56, 56),
            visual_cond=False,
            attention_type="regular",
            baked_timesteps=tuple(_FULL_BAKED_TIMESTEPS),
            baked_latent_size=128,
            baked_visual_modulation=True,
        ),
        vae=VaeConfig(
            in_channels=3,
            out_channels=3,
            latent_channels=16,
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            norm_num_groups=32,
            act_fn="silu",
            scaling_factor=0.3611,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            mid_block_add_attention=True,
            use_quant_conv=False,
            use_post_quant_conv=False,
        ),
    )
    doc = build_runtime_config(cfg, 5)
    assert doc["tile_size"] == 1024
    assert doc["num_dit_chunks"] == 5
    assert doc["default_upscale_factor"] == 4
    assert doc["one_step_t_by_factor"] == {"1": 0.05, "2": 0.15, "4": 0.244}


def test_build_rejects_oversized_blocks_before_schema_generation(tmp_path: Path) -> None:
    import json

    from families.kandinsky_imagesr.tests.test_checkpoint import _write_tiny_checkpoint

    ckpt = _write_tiny_checkpoint(tmp_path)
    t_cfg = json.loads((ckpt / "transformer" / "config.json").read_text(encoding="utf-8"))
    t_cfg["num_visual_blocks"] = 1000
    (ckpt / "transformer" / "config.json").write_text(json.dumps(t_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="num_visual_blocks"):
        build(_valid_request(model_dir=ckpt), None)
