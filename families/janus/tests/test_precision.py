# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Janus work precision: fp16 (the default) tracks fp32 at a tiny model config."""

from __future__ import annotations

import numpy as np
import pytest

CFG = dict(
    hidden_size=64,
    num_attention_heads=4,
    num_hidden_layers=2,
    image_size=32,
    patch_size=8,
    layer_norm_eps=1e-6,
    mlp_ratio=4.0,
    depth=2,
    projection_dim=48,
)


def tiny_weights(seed: int = 0) -> dict:
    """Random float32 weights for every tensor the engine reads."""
    rng = np.random.default_rng(seed)
    width, patch = CFG["hidden_size"], CFG["patch_size"]
    length = (CFG["image_size"] // patch) ** 2
    inner = int(width * CFG["mlp_ratio"])
    weights = {}

    def normal(*shape, scale=0.05):
        return rng.normal(0.0, scale, shape).astype(np.float32)

    def linear(name, out, inp):
        weights[name + ".weight"] = normal(out, inp, scale=inp**-0.5)
        weights[name + ".bias"] = normal(out)

    def norm(name):
        weights[name + ".weight"] = (1 + normal(width)).astype(np.float32)
        weights[name + ".bias"] = normal(width)

    weights["vision_model.embeddings.patch_embedding.weight"] = normal(width, 3, patch, patch)
    weights["vision_model.embeddings.patch_embedding.bias"] = normal(width)
    weights["vision_model.embeddings.position_embedding.weight"] = normal(length, width, scale=0.5)
    for index in range(CFG["num_hidden_layers"]):
        prefix = f"vision_model.encoder.layers.{index}"
        norm(prefix + ".layer_norm1")
        norm(prefix + ".layer_norm2")
        for name in ("q_proj", "k_proj", "v_proj", "projection_layer"):
            linear(f"{prefix}.self_attn.{name}", width, width)
        linear(prefix + ".mlp.fc1", inner, width)
        linear(prefix + ".mlp.fc2", width, inner)
    norm("vision_model.post_layernorm")
    linear("aligner.fc1", CFG["projection_dim"], width)
    linear("aligner.hidden_layers.0", CFG["projection_dim"], CFG["projection_dim"])
    return weights


def run_plan(plan, pixels):
    """Run a serialized plan on ``pixels``; return the float32 image features."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.from_numpy(pixels).cuda()
    output = torch.empty(tuple(engine.get_tensor_shape("image_features")), device="cuda")
    assert engine.get_tensor_dtype("image_features") == trt.float32
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("image_features", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return output.cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_engine_tracks_fp32():
    """The fp16 engine gives the fp32 engine's features closely, with fp32 input and output."""
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    from families.janus.model import build_engine

    weights = tiny_weights()
    size = CFG["image_size"]
    pixels = np.random.default_rng(1).uniform(-1, 1, (1, 3, size, size)).astype(np.float32)
    features = {
        p: run_plan(build_engine(weights, CFG, precision=p), pixels) for p in ("fp32", "fp16")
    }
    assert np.isfinite(features["fp16"]).all()
    reference = features["fp32"].astype(np.float64)
    error = np.linalg.norm(features["fp16"] - reference) / np.linalg.norm(reference)
    assert error < 0.01


def test_unknown_precision_is_rejected():
    from families.janus.model import build_engine

    with pytest.raises(KeyError):
        build_engine({}, CFG, precision="bf16")
