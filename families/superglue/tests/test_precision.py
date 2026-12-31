# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.superglue.onnx_export import _networks, to_fp16


def _tiny_model():
    import torch
    from transformers import SuperGlueConfig, SuperGlueForKeypointMatching

    torch.manual_seed(0)
    config = SuperGlueConfig(
        hidden_size=32,
        keypoint_encoder_sizes=[8, 16],
        gnn_layers_types=["self", "cross"],
        num_attention_heads=4,
        sinkhorn_iterations=5,
    )
    return SuperGlueForKeypointMatching(config).eval()


def _match(model, inputs):
    import torch

    with torch.inference_mode():
        return model._match_image_pair(*inputs[:3], 48, 64, mask=inputs[3])[:2]


def test_fp16_keeps_the_detector_and_the_optimal_transport_fp32():
    import torch

    model = to_fp16(_tiny_model())
    for module in (model.keypoint_encoder, model.gnn, model.final_projection):
        assert {value.dtype for value in module.parameters()} == {torch.float16}
    assert {value.dtype for value in model.keypoint_detector.parameters()} == {torch.float32}
    assert model.bin_score.dtype == torch.float32


def test_fp16_matcher_follows_fp32():
    import torch

    torch.manual_seed(1)
    points = torch.rand(1, 2, 12, 2) * torch.tensor([64.0, 48.0])
    descriptors = torch.nn.functional.normalize(torch.randn(1, 2, 12, 32), dim=-1)
    scores = torch.rand(1, 2, 12)
    mask = torch.ones(1, 2, 12, dtype=torch.bool)
    mask[0, 1, 10:] = False
    inputs = (points, descriptors, scores, mask)
    model = _tiny_model()
    _, expected = _match(model, inputs)
    _, actual = _match(to_fp16(model), inputs)
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.02)


def test_unknown_precision_is_rejected():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        _networks(object(), "bf16")
