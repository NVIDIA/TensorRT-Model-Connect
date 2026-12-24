# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AltCLIP engines at a tiny config: the fp16 build (the default) tracks the fp32 build."""

from __future__ import annotations

import numpy as np
import pytest

WIDTH, HEADS, LAYERS, INTERMEDIATE, PROJECTION, IMAGE, PATCH = 64, 4, 2, 128, 32, 28, 14


def tiny_config() -> dict:
    """The resolved vision config of the tiny checkpoint."""
    return {
        "hidden_size": WIDTH,
        "num_attention_heads": HEADS,
        "num_hidden_layers": LAYERS,
        "intermediate_size": INTERMEDIATE,
        "image_size": IMAGE,
        "patch_size": PATCH,
        "layer_norm_eps": 1e-5,
        "projection_dim": PROJECTION,
    }


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights for every tensor the engine reads."""
    rng = np.random.default_rng(seed)

    def normal(*shape, scale=0.05):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    def norm(prefix):
        return {f"{prefix}.weight": 1 + normal(WIDTH), f"{prefix}.bias": normal(WIDTH)}

    def linear(prefix, out, inp, bias=True):
        values = {f"{prefix}.weight": normal(out, inp)}
        if bias:
            values[f"{prefix}.bias"] = normal(out)
        return values

    length = (IMAGE // PATCH) ** 2 + 1
    weights = {
        "vision_model.embeddings.patch_embedding.weight": normal(WIDTH, 3, PATCH, PATCH),
        "vision_model.embeddings.class_embedding": normal(WIDTH, scale=0.5),
        "vision_model.embeddings.position_embedding.weight": normal(length, WIDTH, scale=0.5),
    }
    weights.update(norm("vision_model.pre_layrnorm"))
    weights.update(norm("vision_model.post_layernorm"))
    weights.update(linear("visual_projection", PROJECTION, WIDTH, bias=False))
    for index in range(LAYERS):
        prefix = f"vision_model.encoder.layers.{index}"
        weights.update(norm(f"{prefix}.layer_norm1"))
        weights.update(norm(f"{prefix}.layer_norm2"))
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            weights.update(linear(f"{prefix}.self_attn.{name}", WIDTH, WIDTH))
        weights.update(linear(f"{prefix}.mlp.fc1", INTERMEDIATE, WIDTH))
        weights.update(linear(f"{prefix}.mlp.fc2", WIDTH, INTERMEDIATE))
    return weights


def run_engine(plan: bytes, pixels: np.ndarray) -> np.ndarray:
    """Run one plan on ``pixels`` ``[1, 3, IMAGE, IMAGE]`` and return the embedding."""
    torch = pytest.importorskip("torch")
    trt = pytest.importorskip("tensorrt")
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.from_numpy(pixels).cuda()
    out = torch.empty((1, PROJECTION), device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("pooled_features", out.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return out.cpu().numpy()[0]


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_fp32():
    """The fp16 engine gives the fp32 engine's unit embedding closely, with fp32 I/O."""
    pytest.importorskip("tensorrt")
    from families.altclip.model import build_engine

    weights, cfg = tiny_weights(), tiny_config()
    pixels = np.random.default_rng(1).normal(0, 1, (1, 3, IMAGE, IMAGE)).astype(np.float32)
    reference = run_engine(build_engine(weights, cfg, precision="fp32"), pixels)
    actual = run_engine(build_engine(weights, cfg, precision="fp16"), pixels)
    assert np.isfinite(actual).all()
    assert np.linalg.norm(actual) == pytest.approx(1.0, abs=1e-5)
    assert float(np.dot(actual, reference)) > 0.999


def test_unknown_precision_is_rejected():
    pytest.importorskip("tensorrt")
    from families.altclip.model import build_engine

    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build_engine(tiny_weights(), tiny_config(), precision="bf16")
