# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HyperCLOVAX vision build precisions: fp16 keeps float32 I/O and tracks the fp32 engine."""

from __future__ import annotations

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.hyperclovax_vision import model  # noqa: E402

# A tiny encoder at the native 224-pixel geometry: 64 wide, 4 heads, 2 blocks (the second
# one global), a 256-wide merger and a 32-wide projector.
CFG = {
    "hidden_size": 64,
    "num_heads": 4,
    "depth": 2,
    "intermediate_size": 128,
    "out_hidden_size": 64,
    "fullatt_block_indexes": [1],
    "projector_width": 32,
}


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights with every tensor the engine reads, at the tiny geometry."""
    rng = np.random.default_rng(seed)
    width, inner = CFG["hidden_size"], CFG["intermediate_size"]
    merged, out = 4 * width, CFG["out_hidden_size"]

    def normal(*shape, scale=0.05):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    def norm_weight(size=width):
        return (1.0 + normal(size, scale=0.1)).astype(np.float32)

    weights = {
        "vision.patch_embed.proj.weight": normal(width, 3, 2, 14, 14, scale=0.02),
        "vision.merger.ln_q.weight": norm_weight(),
        "vision.merger.mlp.0.weight": normal(merged, merged),
        "vision.merger.mlp.0.bias": normal(merged),
        "vision.merger.mlp.2.weight": normal(out, merged),
        "vision.merger.mlp.2.bias": normal(out),
        "projector.weight": normal(CFG["projector_width"], out, scale=0.2),
        "projector.bias": normal(CFG["projector_width"]),
    }
    for index in range(CFG["depth"]):
        block = f"vision.blocks.{index}."
        weights[block + "attn.qkv.weight"] = normal(3 * width, width, scale=0.2)
        weights[block + "attn.qkv.bias"] = normal(3 * width)
        weights[block + "attn.proj.weight"] = normal(width, width, scale=0.2)
        weights[block + "attn.proj.bias"] = normal(width)
        for name, shape in (
            ("gate_proj", (inner, width)),
            ("up_proj", (inner, width)),
            ("down_proj", (width, inner)),
        ):
            weights[block + f"mlp.{name}.weight"] = normal(*shape, scale=0.2)
            weights[block + f"mlp.{name}.bias"] = normal(shape[0])
        for name in ("norm1", "norm2"):
            weights[block + f"{name}.weight"] = norm_weight()
    return weights


def run_engine(plan: bytes, torch, pixels):
    """The feature map of ``plan`` for ``pixels``."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    for name in ("pixel_values", "image_features"):
        assert engine.get_tensor_dtype(name) == trt.float32, name
    context = engine.create_execution_context()
    output = torch.empty(tuple(engine.get_tensor_shape("image_features")), device="cuda")
    context.set_tensor_address("pixel_values", pixels.data_ptr())
    context.set_tensor_address("image_features", output.data_ptr())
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
    pixels = torch.randn(1, 3, 224, 224, device="cuda")
    reference = run_engine(model.build_engine(weights, CFG, precision="fp32"), torch, pixels)
    actual = run_engine(model.build_engine(weights, CFG, precision="fp16"), torch, pixels)
    assert actual.numel() == CFG["projector_width"] * 64
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.999, cosine
