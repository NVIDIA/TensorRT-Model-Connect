# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT parity tests for tiny PoolFormer graphs against Transformers."""

from __future__ import annotations

import numpy as np
import pytest

from families.poolformer import config
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt_plan(plan: bytes, pixels: np.ndarray) -> np.ndarray:
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    inp = torch.from_numpy(np.ascontiguousarray(pixels, dtype=np.float32)).cuda()
    out_shape = tuple(engine.get_tensor_shape("logits"))
    out = torch.empty(out_shape, dtype=torch.float32, device="cuda")
    context.set_tensor_address("pixel_values", inp.data_ptr())
    context.set_tensor_address("logits", out.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return out.cpu().numpy()


def _tiny_model(use_layer_scale: bool):
    import torch
    from transformers import PoolFormerConfig, PoolFormerForImageClassification

    torch.manual_seed(17)
    hf_cfg = PoolFormerConfig(
        num_channels=3,
        num_encoder_blocks=4,
        depths=[1, 2, 2, 1],
        hidden_sizes=[8, 12, 16, 24],
        patch_sizes=[5, 3, 3, 3],
        strides=[2, 2, 2, 2],
        padding=[2, 1, 1, 1],
        pool_size=3,
        mlp_ratio=2.0,
        hidden_act="gelu",
        use_layer_scale=use_layer_scale,
        layer_scale_init_value=0.25,
        num_labels=7,
        id2label={i: f"class_{i}" for i in range(7)},
    )
    ref_model = PoolFormerForImageClassification(hf_cfg).eval().float()
    with torch.no_grad():
        for param in ref_model.parameters():
            if param.ndim == 1:
                param.copy_(torch.randn_like(param) * 0.25)
    cfg = config.Config(
        image_size=32,
        resize_shortest_edge=36,
        num_channels=3,
        num_encoder_blocks=4,
        depths=(1, 2, 2, 1),
        hidden_sizes=(8, 12, 16, 24),
        patch_sizes=(5, 3, 3, 3),
        strides=(2, 2, 2, 2),
        paddings=(2, 1, 1, 1),
        pool_size=3,
        mlp_ratio=2.0,
        use_layer_scale=use_layer_scale,
        group_norm_eps=1e-5,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        labels=[f"class_{i}" for i in range(7)],
        vocabulary_id="",
    )
    return ref_model, cfg


def _compare(use_layer_scale: bool, precision: str, *, offset: float = 0.0) -> float:
    """Largest logit error of a tiny engine against Transformers FP32.

    ``offset`` is added to one channel of the first patch embedding, so the GroupNorm
    inputs reach that size (squared deviations above the fp16 range for 2000).
    """
    import torch

    from families.poolformer import graph

    assert torch.cuda.is_available()
    saved_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        ref_model, cfg = _tiny_model(use_layer_scale)
        bias = "poolformer.encoder.patch_embeddings.0.projection.bias"
        with torch.no_grad():
            ref_model.state_dict()[bias][0] += offset
        weights = {
            k: v.detach().cpu().numpy().astype(np.float32)
            for k, v in ref_model.state_dict().items()
        }
        plan = graph.serialize(weights, cfg, verbose=False, precision=precision)

        rng = np.random.default_rng(42)
        pixels = rng.standard_normal((1, 3, 32, 32)).astype(np.float32)
        with torch.inference_mode():
            ref_logits = ref_model(pixel_values=torch.from_numpy(pixels)).logits.numpy()
        trt_logits = _run_trt_plan(plan, pixels)

        assert trt_logits.shape == ref_logits.shape == (1, 7)
        assert np.isfinite(trt_logits).all()
        return float(np.max(np.abs(trt_logits - ref_logits)))
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved_tf32


@covers_variant(precision="fp32")
@pytest.mark.parametrize("use_layer_scale", [True, False], ids=["layer_scale", "no_layer_scale"])
def test_tiny_poolformer_matches_transformers_fp32(use_layer_scale: bool) -> None:
    max_abs_err = _compare(use_layer_scale, "fp32")
    assert max_abs_err < 1e-4, f"max_abs_err={max_abs_err}"


@covers_variant(precision="fp16")
@pytest.mark.parametrize("offset", [0.0, 2000.0], ids=["plain", "large_norm_input"])
@pytest.mark.parametrize("use_layer_scale", [True, False], ids=["layer_scale", "no_layer_scale"])
def test_tiny_poolformer_matches_transformers_fp16(use_layer_scale: bool, offset: float) -> None:
    max_abs_err = _compare(use_layer_scale, "fp16", offset=offset)
    assert max_abs_err < 2e-2, f"max_abs_err={max_abs_err}"
