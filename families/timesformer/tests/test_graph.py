# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT and Transformers comparison on a non-symmetric small model."""

import numpy as np
import pytest

from families.timesformer.model import CONFIG, weight_shapes


@pytest.mark.gpu
@pytest.mark.trt
def test_divided_space_time_graph_matches_transformers():
    import tensorrt as trt
    import torch
    from transformers import TimesformerConfig, TimesformerForVideoClassification
    from families.timesformer.graph import compile_engine

    config = {
        **CONFIG,
        "image_size": 16,
        "patch_size": 4,
        "num_frames": 3,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
    }
    classes = 5
    random = torch.Generator().manual_seed(428)
    reference = TimesformerForVideoClassification(TimesformerConfig(**config, num_labels=classes))
    with torch.no_grad():
        for name, weight in reference.named_parameters():
            weight.copy_(torch.randn(weight.shape, generator=random) * 0.1)
            if "layernorm" in name and name.endswith("weight"):
                weight.add_(1.0)
    weights = {name: value.detach().numpy() for name, value in reference.state_dict().items()}
    assert {name: value.shape for name, value in weights.items()} == weight_shapes(config, classes)
    pixels = torch.randn((3, 3, 16, 16), generator=random)
    reference.eval()
    with torch.inference_mode():
        expected = reference(pixels.unsqueeze(0)).logits.numpy()
        reversed_reference = reference(pixels.flip(0).unsqueeze(0)).logits.numpy()
    assert np.max(np.abs(expected - reversed_reference)) > 1e-3

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(compile_engine(config, weights))
    assert engine is not None
    context = engine.create_execution_context()
    output = torch.empty((1, classes), dtype=torch.float32, device="cuda")
    for values, target in ((pixels, expected), (pixels.flip(0), reversed_reference)):
        device_pixels = values.contiguous().cuda()
        assert context.set_tensor_address("pixel_values", device_pixels.data_ptr())
        assert context.set_tensor_address("logits", output.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        np.testing.assert_allclose(output.cpu().numpy(), target, atol=1e-5, rtol=1e-5)
