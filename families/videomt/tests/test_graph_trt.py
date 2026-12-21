# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare raw semantic scores before the label-map projection."""

import numpy as np
import pytest

from families.videomt.config import VideomtConfig
from families.videomt.model import _build_engine
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt_fp32(
    plan: bytes, pixel_values: np.ndarray, output_shape: tuple[int, ...]
) -> np.ndarray:
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    inp = torch.from_numpy(np.ascontiguousarray(pixel_values)).to(
        device="cuda", dtype=torch.float32
    )
    out = torch.empty(output_shape, device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("pixel_values", inp.data_ptr())
    assert context.set_tensor_address("semantic_scores", out.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return out.cpu().numpy()


@covers_variant(precision="fp32")
def test_score_grid_matches_transformers():
    import torch
    from transformers import VideomtConfig as HFConfig
    from transformers import VideomtForUniversalSegmentation

    config = VideomtConfig(
        image_size=32,
        patch_size=8,
        hidden_size=32,
        num_attention_heads=4,
        num_hidden_layers=3,
        num_queries=6,
        num_blocks=2,
        num_register_tokens=2,
        num_upscale_blocks=2,
        mlp_ratio=4,
        layer_norm_eps=1e-6,
        labels=("person", "dog", "horse"),
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        rescale_factor=1 / 255,
    )
    model = VideomtForUniversalSegmentation(
        HFConfig(
            image_size=config.image_size,
            patch_size=config.patch_size,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            num_hidden_layers=config.num_hidden_layers,
            num_queries=config.num_queries,
            num_blocks=config.num_blocks,
            num_register_tokens=config.num_register_tokens,
            num_upscale_blocks=config.num_upscale_blocks,
            mlp_ratio=config.mlp_ratio,
            layer_norm_eps=config.layer_norm_eps,
            num_labels=config.num_labels,
            attn_implementation="eager",
        )
    ).eval()
    rng = np.random.default_rng(0)
    state = model.state_dict()
    with torch.no_grad():
        for key, param in model.named_parameters():
            if not key.startswith("query_updater"):
                noise = torch.from_numpy(rng.normal(0, 0.15, param.shape).astype(np.float32))
                if param.ndim >= 2:
                    param.copy_(noise)
                else:
                    param.add_(noise)
        pixels = rng.standard_normal((1, 3, 32, 32), dtype=np.float32)
        inputs = torch.from_numpy(pixels[:, None])
        state["attn_mask_probs"].zero_()
        baseline = model(pixel_values_videos=inputs)
        state["attn_mask_probs"].fill_(1.0)
        pred = model(pixel_values_videos=inputs)
        torch.testing.assert_close(
            baseline.masks_queries_logits, pred.masks_queries_logits, rtol=0, atol=0
        )
        torch.testing.assert_close(
            baseline.class_queries_logits, pred.class_queries_logits, rtol=0, atol=0
        )
        probabilities = pred.class_queries_logits.softmax(-1)[..., :-1]
        expected = torch.einsum(
            "bqc,bqhw->bchw", probabilities, pred.masks_queries_logits.sigmoid()
        )
        # Softmax retains the null class in its denominator before slicing it away.
        invalid = torch.einsum(
            "bqc,bqhw->bchw",
            pred.class_queries_logits[..., :-1].softmax(-1),
            pred.masks_queries_logits.sigmoid(),
        )
        assert (invalid - expected).abs().max().item() > 1e-3
    plan = _build_engine(
        {key: value.detach().numpy() for key, value in state.items()},
        config,
        verbose=False,
        precision="fp32",
    )
    actual = _run_trt_fp32(plan, pixels, tuple(expected.shape))
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-4, rtol=1e-4)
