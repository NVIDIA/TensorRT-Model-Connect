# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""C-RADIO build precisions: the fp16 engine keeps float32 I/O and tracks the fp32 engine."""

from __future__ import annotations

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import checkpoint as ckpt  # noqa: E402
from .. import model  # noqa: E402

# A tiny C-RADIO: 64 wide, 4 heads, 2 blocks, a 4 x 4 patch grid.
D, MLP, LAYERS, HEADS, PATCH, GRID, PREFIX = 64, 256, 2, 4, 16, 4, 16


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights with every tensor the engine reads, at the tiny geometry."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    prefix = "model.patch_generator."
    weights = {
        "input_conditioner.norm_mean": np.full((3, 1, 1), 0.5, np.float32),
        "input_conditioner.norm_std": np.full((3, 1, 1), 0.25, np.float32),
        prefix + "cls_token.token": normal(PREFIX, D),
        prefix + "embedder.weight": normal(D, 3 * PATCH * PATCH),
        prefix + "pos_embed": normal(GRID * GRID, D),
    }
    for index in range(LAYERS):
        block = f"model.blocks.{index}."
        weights.update(
            {
                block + "attn.qkv.weight": normal(3 * D, D),
                block + "attn.qkv.bias": normal(3 * D),
                block + "attn.proj.weight": normal(D, D),
                block + "attn.proj.bias": normal(D),
                block + "mlp.fc1.weight": normal(MLP, D),
                block + "mlp.fc1.bias": normal(MLP),
                block + "mlp.norm.weight": np.ones(MLP, np.float32),
                block + "mlp.norm.bias": normal(MLP),
                block + "mlp.fc2.weight": normal(D, MLP),
                block + "mlp.fc2.bias": normal(D),
            }
        )
        for norm in ("norm1", "norm2"):
            weights[block + f"{norm}.weight"] = np.ones(D, np.float32)
            weights[block + f"{norm}.bias"] = normal(D)
    return weights


def use_tiny_geometry(monkeypatch) -> None:
    """Put the tiny geometry in place of the released one."""
    for name, value in {
        "HIDDEN": D,
        "HEADS": HEADS,
        "LAYERS": LAYERS,
        "MLP_WIDTH": MLP,
        "IMAGE_SIZE": GRID * PATCH,
        "PATCH_TOKENS": GRID * GRID,
    }.items():
        monkeypatch.setattr(ckpt, name, value)


@pytest.fixture
def tiny_geometry(monkeypatch):
    """The tiny geometry in place of the released one."""
    use_tiny_geometry(monkeypatch)


def run_engine(plan: bytes, torch, pixels):
    """Both outputs of ``plan`` for ``pixels``, flattened and concatenated."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine is not None
    for name in ("pixel_values", "patch_features", "summary_features"):
        assert engine.get_tensor_dtype(name) == trt.float32, name
    context = engine.create_execution_context()
    outputs = {
        name: torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        for name in ("patch_features", "summary_features")
    }
    context.set_tensor_address("pixel_values", pixels.data_ptr())
    for name, tensor in outputs.items():
        context.set_tensor_address(name, tensor.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return torch.cat([tensor.reshape(-1) for tensor in outputs.values()])


def test_build_engine_rejects_other_precisions() -> None:
    """Only fp16 and fp32 are built."""
    with pytest.raises(ValueError, match="fp16 or fp32"):
        model.build_engine({}, verbose=False, precision="bf16")


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_float32(tiny_geometry) -> None:
    """The fp16 engine builds, keeps float32 I/O and tracks the float32 engine."""
    torch = pytest.importorskip("torch")
    weights = tiny_weights()
    pixels = torch.rand(1, 3, GRID * PATCH, GRID * PATCH, device="cuda")
    reference = run_engine(
        model.build_engine(weights, verbose=False, precision="fp32"), torch, pixels
    )
    half = model.build_engine(weights, verbose=False, precision="fp16")
    actual = run_engine(half, torch, pixels)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.999, cosine
