# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fp16 engine (the default) against the fp32 engine on a tiny random checkpoint."""

import json
from pathlib import Path

import pytest

from families.prompt_depth_anything import model

HIDDEN, LAYERS, HEADS, PATCH, GRID = 64, 4, 4, 14, 4


def tiny_checkpoint(root: Path):
    """A random tiny checkpoint saved by Transformers, with the family's processor settings."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.PromptDepthAnythingConfig(
        backbone_config=transformers.Dinov2Config(
            hidden_size=HIDDEN,
            num_hidden_layers=LAYERS,
            num_attention_heads=HEADS,
            intermediate_size=4 * HIDDEN,
            patch_size=PATCH,
            image_size=PATCH * GRID,
            out_indices=[1, 2, 3, 4],
            reshape_hidden_states=False,
        ),
        patch_size=PATCH,
        reassemble_hidden_size=HIDDEN,
        neck_hidden_sizes=[16, 32, 64, 64],
        fusion_hidden_size=32,
        head_hidden_size=16,
        depth_estimation_type="metric",
    )
    depth = transformers.PromptDepthAnythingForDepthEstimation(config)
    # Default init gives a constant depth map (zero head); use fan-in scaled random weights.
    with torch.no_grad():
        for name, param in depth.named_parameters():
            if param.dim() > 1 or name.startswith("head."):
                param.copy_(torch.randn(param.shape) / max(param[0].numel(), 1) ** 0.5)
    depth.save_pretrained(root)
    processor = {
        "size": {"height": PATCH * GRID, "width": PATCH * GRID},
        "keep_aspect_ratio": True,
        "ensure_multiple_of": PATCH,
        "resample": 3,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
    }
    (root / "preprocessor_config.json").write_text(json.dumps(processor))
    cfg, _ = model.resolve(root)
    return model._load_tensors(root), cfg


def run_engine(plan: bytes, pixels):
    """Run one plan on a CUDA tensor and return the flattened depth."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert engine.get_tensor_dtype("predicted_depth") == trt.float32
    context = engine.create_execution_context()
    out = torch.empty(tuple(engine.get_tensor_shape("predicted_depth")), device="cuda")
    context.set_tensor_address("pixel_values", pixels.data_ptr())
    context.set_tensor_address("predicted_depth", out.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out.reshape(-1)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_the_fp32_engine(tmp_path):
    """fp16 keeps float32 I/O and gives depth close to the fp32 engine."""
    torch = pytest.importorskip("torch")
    tensors, cfg = tiny_checkpoint(tmp_path)
    pixels = torch.randn(1, 3, cfg["image_size"], cfg["image_size"], device="cuda")
    full = model.build_engine(tensors, cfg, precision="fp32")
    half = model.build_engine(tensors, cfg, precision="fp16")
    reference, actual = run_engine(full, pixels), run_engine(half, pixels)
    assert reference.std().item() > 0.01
    assert torch.isfinite(actual).all()
    error = (actual - reference).abs().max() / (reference.max() - reference.min())
    assert error.item() < 0.01
