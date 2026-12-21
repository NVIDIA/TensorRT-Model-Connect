# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.efficientloftr.onnx_export import fuse_repvgg_blocks, prepare


def _tiny_model():
    import torch
    from transformers import EfficientLoFTRConfig, EfficientLoFTRForKeypointMatching

    torch.manual_seed(0)
    config = EfficientLoFTRConfig(
        stage_num_blocks=[1, 2, 2, 2],
        out_features=[8, 8, 16, 32],
        hidden_size=32,
        num_attention_heads=4,
        num_attention_layers=1,
        fine_matching_slice_dim=4,
    )
    model = EfficientLoFTRForKeypointMatching(config).eval()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.weight.uniform_(0.5, 1.5)
                module.bias.uniform_(-0.2, 0.2)
                module.running_mean.uniform_(-0.2, 0.2)
                module.running_var.uniform_(0.5, 2.0)
    return model


def test_fused_repvgg_backbone_matches_the_branches():
    import torch

    model = _tiny_model()
    pixels = torch.rand(2, 1, 64, 64)
    with torch.inference_mode():
        expected = model.efficientloftr.backbone(pixels)
    assert fuse_repvgg_blocks(model) == 7
    with torch.inference_mode():
        actual = model.efficientloftr.backbone(pixels)
    for value, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, reference, rtol=1e-4, atol=1e-5)


def test_fp16_keeps_matching_inputs_and_rotary_tables_fp32():
    import torch

    model = prepare(_tiny_model(), "fp16")
    features = model.efficientloftr.module
    assert {value.dtype for value in features.backbone.parameters()} == {torch.float16}
    assert {value.dtype for value in features.local_feature_transformer.parameters()} == {
        torch.float16
    }
    assert {value.dtype for value in model.refinement_layer.module.parameters()} == {torch.float16}
    assert features.rotary_emb.inv_freq.dtype == torch.float32


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        prepare(object(), "bf16")
