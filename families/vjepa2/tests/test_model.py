# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The fp16 V-JEPA2 graph of a tiny random checkpoint against the Transformers encoder."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest

PREPROCESSING = {
    "do_resize": True,
    "do_center_crop": True,
    "do_rescale": True,
    "do_normalize": True,
    "resample": 2,
    "image_mean": [0.485, 0.456, 0.406],
    "image_std": [0.229, 0.224, 0.225],
    "rescale_factor": 1 / 255,
    "crop_size": {"height": 32, "width": 32},
    "size": {"shortest_edge": 36},
}


class _Writer:
    def __init__(self):
        self.files = {}

    def set_header(self, **_):
        pass

    def add_bytes(self, name, data):
        self.files[name] = data

    def add_json(self, name, data):
        self.files[name] = data


def _tiny_checkpoint(tmp_path):
    import torch
    from transformers import VJEPA2Config, VJEPA2Model

    torch.manual_seed(0)
    config = VJEPA2Config(
        hidden_size=96,
        num_attention_heads=2,
        num_hidden_layers=2,
        mlp_ratio=2.0,
        frames_per_clip=4,
        tubelet_size=2,
        crop_size=32,
        patch_size=16,
        pred_hidden_size=48,
        pred_num_attention_heads=2,
        pred_num_hidden_layers=1,
    )
    config.use_SiLU = False  # read by the family; the published config.json carries it
    model = VJEPA2Model(config).eval()
    model.save_pretrained(tmp_path)
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(PREPROCESSING))
    return model


def test_precision_and_quantization_are_checked_before_weights(tmp_path):
    from families.vjepa2.model import build

    (tmp_path / "config.json").write_text(json.dumps({"frames_per_clip": 4, "crop_size": 32}))
    (tmp_path / "video_preprocessor_config.json").write_text(json.dumps(PREPROCESSING))
    request = BuildRequest(
        tmp_path, tmp_path / "out.bundle", "vjepa2", "video_to_token_features", "fp16"
    )
    for update in ({"precision": "bf16"}, {"quantization": "int8"}, {"max_batch_size": 2}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), _Writer())


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_encoder_matches_transformers(tmp_path):
    import tensorrt as trt
    import torch
    from families.vjepa2.model import build

    model = _tiny_checkpoint(tmp_path)
    writer = _Writer()
    build(
        BuildRequest(
            tmp_path, tmp_path / "out.bundle", "vjepa2", "video_to_token_features", "fp16"
        ),
        writer,
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        writer.files["model.plan"]
    )
    context = engine.create_execution_context()
    pixels = torch.randn(1, 4, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    features = torch.empty(8, 96, device="cuda")
    source = pixels.permute(0, 2, 1, 3, 4).contiguous().cuda()
    assert context.set_tensor_address("pixel_values", source.data_ptr())
    assert context.set_tensor_address("features", features.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    with torch.no_grad():
        expected = model.cuda()(
            pixel_values_videos=pixels.cuda(), skip_predictor=True
        ).last_hidden_state[0]
    assert torch.isfinite(features).all()
    cosine = torch.nn.functional.cosine_similarity(features, expected, dim=-1)
    assert float(cosine.min()) > 0.999
    torch.testing.assert_close(features, expected, atol=3e-2, rtol=3e-2)
