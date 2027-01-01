# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIMv2 build precisions: the fp16 engine keeps float32 I/O and tracks the fp32 engine."""

from __future__ import annotations

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.aimv2 import model  # noqa: E402

# A tiny AIMv2: 64 wide, 4 heads, 2 blocks, a 4 x 4 patch grid, 32-wide projection.
CFG = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "image_size": 32,
    "patch_size": 8,
    "rms_norm_eps": 1e-5,
    "projection_dim": 32,
}


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights with every tensor the engine reads, at the tiny geometry."""
    rng = np.random.default_rng(seed)
    width, inner, patch = CFG["hidden_size"], CFG["intermediate_size"], CFG["patch_size"]
    length = (CFG["image_size"] // patch) ** 2

    def normal(*shape, scale=0.05):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    def norm_weight():
        return (1.0 + normal(width, scale=0.1)).astype(np.float32)

    weights = {
        "vision_model.embeddings.patch_embed.weight": normal(width, 3, patch, patch),
        "vision_model.embeddings.patch_embed.bias": normal(width),
        "vision_model.embeddings.rms_norm.weight": norm_weight(),
        "vision_model.embeddings.position_embedding.weight": normal(length, width, scale=0.5),
        "vision_model.rms_norm.weight": norm_weight(),
        "vision_model.head.cls_token": normal(1, 1, width, scale=0.5),
        "vision_model.head.output_proj.weight": normal(width, width),
        "vision_model.head.output_proj.bias": normal(width),
        "visual_projection.weight": normal(CFG["projection_dim"], width),
    }
    for name in ("k_proj", "v_proj"):
        weights[f"vision_model.head.{name}.weight"] = normal(width, width)
    for index in range(CFG["num_hidden_layers"]):
        block = f"vision_model.encoder.layers.{index}."
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            weights[block + f"attention.{name}.weight"] = normal(width, width, scale=0.2)
        weights[block + "ffn.gate_proj.weight"] = normal(inner, width, scale=0.2)
        weights[block + "ffn.up_proj.weight"] = normal(inner, width, scale=0.2)
        weights[block + "ffn.down_proj.weight"] = normal(width, inner, scale=0.2)
        for name in ("rms_norm1", "rms_norm2"):
            weights[block + f"{name}.weight"] = norm_weight()
    return weights


def run_engine(plan: bytes, torch, pixels):
    """The embedding of ``plan`` for ``pixels``."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    for name in ("pixel_values", "pooled_features"):
        assert engine.get_tensor_dtype(name) == trt.float32, name
    context = engine.create_execution_context()
    output = torch.empty(tuple(engine.get_tensor_shape("pooled_features")), device="cuda")
    context.set_tensor_address("pixel_values", pixels.data_ptr())
    context.set_tensor_address("pooled_features", output.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return output.reshape(-1)


def test_build_engine_rejects_other_precisions() -> None:
    """Only fp16 and fp32 are built."""
    with pytest.raises(ValueError, match="fp16 or fp32"):
        model.build_engine({}, CFG, precision="bf16")


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_float32() -> None:
    """The fp16 engine builds, keeps float32 I/O and tracks the float32 engine."""
    torch = pytest.importorskip("torch")
    weights = tiny_weights()
    size = CFG["image_size"]
    pixels = torch.randn(1, 3, size, size, device="cuda")
    reference = run_engine(model.build_engine(weights, CFG, precision="fp32"), torch, pixels)
    actual = run_engine(model.build_engine(weights, CFG, precision="fp16"), torch, pixels)
    assert torch.isfinite(actual).all()
    assert torch.linalg.vector_norm(actual).item() == pytest.approx(1.0, abs=1e-4)
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.999, cosine
