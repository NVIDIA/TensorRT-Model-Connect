# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VideoLLaMA3 build precisions: the fp16 engine keeps float32 I/O and tracks the fp32 engine."""

from __future__ import annotations

import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.video_llama_3 import model  # noqa: E402

# A tiny VideoLLaMA3 vision tower: 64 wide, 4 heads, 2 blocks, the 16 x 16 patch grid of the
# fixed 224 x 224 image, and a 32-wide projector.
CFG = {
    "hidden_size": 64,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 128,
    "patch_size": 14,
    "layer_norm_eps": 1e-6,
    "image_size": 224,
    "projection_dim": 32,
}


def tiny_weights(seed: int = 0) -> dict[str, np.ndarray]:
    """Random float32 weights with every tensor the engine reads, at the tiny geometry."""
    rng = np.random.default_rng(seed)
    width, inner, patch = CFG["hidden_size"], CFG["intermediate_size"], CFG["patch_size"]
    projection = CFG["projection_dim"]

    def normal(*shape, scale=0.05):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    def norm(prefix):
        weights[prefix + ".weight"] = (1.0 + normal(width, scale=0.1)).astype(np.float32)
        weights[prefix + ".bias"] = normal(width, scale=0.1)

    def linear(prefix, out, inp, scale=0.2):
        weights[prefix + ".weight"] = normal(out, inp, scale=scale)
        weights[prefix + ".bias"] = normal(out, scale=0.05)

    weights = {
        "vision_model.embeddings.patch_embedding.weight": normal(width, 3, patch, patch),
        "vision_model.embeddings.patch_embedding.bias": normal(width),
    }
    for index in range(CFG["num_hidden_layers"]):
        block = f"vision_model.encoder.layers.{index}."
        norm(block + "layer_norm1")
        norm(block + "layer_norm2")
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            linear(block + f"self_attn.{name}", width, width)
        linear(block + "mlp.fc1", inner, width)
        linear(block + "mlp.fc2", width, inner)
    norm("vision_model.post_layernorm")
    linear("projector.readout.0", projection, width)
    linear("projector.readout.2", projection, projection)
    return weights


def run_engine(plan: bytes, torch, pixels):
    """The flattened image features of ``plan`` for ``pixels``."""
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
    pixels = torch.rand(1, 3, 224, 224, device="cuda") * 2 - 1
    reference = run_engine(model.build_engine(weights, CFG, precision="fp32"), torch, pixels)
    actual = run_engine(model.build_engine(weights, CFG, precision="fp16"), torch, pixels)
    assert actual.numel() == CFG["projection_dim"] * 16 * 16
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.999, cosine
