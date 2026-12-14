# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""fp16 and fp32 engines of a tiny DINOv2-with-registers checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from .. import model  # noqa: E402

D, FFN, LAYERS, HEADS, PATCH, GRID, REGISTERS = 128, 512, 2, 4, 14, 4, 4


def tiny_config() -> dict:
    """The geometry ``config.resolve`` would return for a tiny checkpoint."""
    return {
        "hidden_size": D,
        "intermediate_size": FFN,
        "num_layers": LAYERS,
        "num_heads": HEADS,
        "head_dim": D // HEADS,
        "eps": 1e-6,
        "patch_size": PATCH,
        "trained_grid": GRID,
        "grid": GRID,
        "image_size": GRID * PATCH,
        "num_register_tokens": REGISTERS,
        "qkv_bias": True,
    }


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights with every tensor the engine reads, at a tiny geometry."""
    rng = np.random.default_rng(seed)

    def normal(*shape):
        return rng.normal(0.0, 0.05, shape).astype(np.float32)

    weights = {
        "embeddings.cls_token": normal(1, 1, D),
        "embeddings.register_tokens": normal(1, REGISTERS, D),
        "embeddings.position_embeddings": normal(1, GRID * GRID + 1, D),
        "embeddings.patch_embeddings.projection.weight": normal(D, 3, PATCH, PATCH),
        "embeddings.patch_embeddings.projection.bias": normal(D),
        "layernorm.weight": np.ones(D, np.float32),
        "layernorm.bias": normal(D),
    }
    for layer in range(LAYERS):
        prefix = f"encoder.layer.{layer}"
        for norm in ("norm1", "norm2"):
            weights[f"{prefix}.{norm}.weight"] = np.ones(D, np.float32)
            weights[f"{prefix}.{norm}.bias"] = normal(D)
        for scale in ("layer_scale1", "layer_scale2"):
            weights[f"{prefix}.{scale}.lambda1"] = normal(D)
        for name in ("query", "key", "value"):
            weights[f"{prefix}.attention.attention.{name}.weight"] = normal(D, D)
            weights[f"{prefix}.attention.attention.{name}.bias"] = normal(D)
        weights[f"{prefix}.attention.output.dense.weight"] = normal(D, D)
        weights[f"{prefix}.attention.output.dense.bias"] = normal(D)
        weights[f"{prefix}.mlp.fc1.weight"] = normal(FFN, D)
        weights[f"{prefix}.mlp.fc1.bias"] = normal(FFN)
        weights[f"{prefix}.mlp.fc2.weight"] = normal(D, FFN)
        weights[f"{prefix}.mlp.fc2.bias"] = normal(D)
    return weights


class Engine:
    """A deserialized plan that can be run on CUDA tensors."""

    def __init__(self, plan: bytes) -> None:
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
        assert self.engine is not None
        self.context = self.engine.create_execution_context()

    def run(self, torch, value, output: str = "last_hidden_state"):
        assert self.engine.get_tensor_dtype("pixel_values") == trt.float32
        assert self.engine.get_tensor_dtype(output) == trt.float32
        out = torch.empty(tuple(self.engine.get_tensor_shape(output)), device="cuda")
        self.context.set_tensor_address("pixel_values", value.data_ptr())
        self.context.set_tensor_address(output, out.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return out.reshape(-1)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_the_float32_engine() -> None:
    """The fp16 engine keeps float32 I/O and stays close to the float32 one."""
    torch = pytest.importorskip("torch")
    weights, cfg = tiny_weights(), tiny_config()
    size = cfg["image_size"]
    pixels = torch.randn(1, 3, size, size, device="cuda")
    full = Engine(model.build_engine(weights, cfg, dtype=np.float32)).run(torch, pixels)
    half = Engine(model.build_engine(weights, cfg, dtype=np.float16)).run(torch, pixels)
    assert torch.isfinite(half).all()
    cosine = torch.nn.functional.cosine_similarity(full, half, dim=0).item()
    assert cosine > 0.999, cosine


def test_build_refuses_other_precisions(tmp_path: Path) -> None:
    """fp16 (the default) and fp32 are the qualified precisions."""
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="dinov2_with_registers",
        task="image_to_token_and_pooled_features",
        precision="bf16",
    )
    with pytest.raises(NotImplementedError, match="precision=fp16 or fp32"):
        model.build(request, None)
