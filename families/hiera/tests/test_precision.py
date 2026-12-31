# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU tests: fp16 and fp32 engines of a small random Hiera agree."""

import numpy as np
import pytest

from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

# Four stages over a 16x16 token grid: four mask units in the first stages, then
# global attention, as in the real model config.
_CFG = {
    "image_size": [64, 64],
    "embed_dim": 32,
    "embed_dim_multiplier": 2.0,
    "depths": [1, 2, 2, 1],
    "num_heads": [1, 2, 4, 8],
    "masked_unit_attention": [True, True, False, False],
    "layer_norm_eps": 1e-6,
}


def _random_weights():
    rng = np.random.default_rng(0)
    embed = _CFG["embed_dim"]
    shapes = {
        "embeddings.patch_embeddings.projection.weight": (embed, 3, 7, 7),
        "embeddings.patch_embeddings.projection.bias": (embed,),
        "embeddings.position_embeddings": (1, 256, embed),
    }
    width = embed
    for stage, depth in enumerate(_CFG["depths"]):
        out = embed * 2**stage
        for index in range(depth):
            layer = f"encoder.stages.{stage}.layers.{index}"
            shapes[f"{layer}.layernorm_before.weight"] = (width,)
            shapes[f"{layer}.layernorm_before.bias"] = (width,)
            if width != out:
                shapes[f"{layer}.proj.weight"] = (out, width)
                shapes[f"{layer}.proj.bias"] = (out,)
            for name, rows, cols in (
                ("attn.qkv", 3 * out, width),
                ("attn.proj", out, out),
                ("mlp.fc1", 4 * out, out),
                ("mlp.fc2", out, 4 * out),
            ):
                shapes[f"{layer}.{name}.weight"] = (rows, cols)
                shapes[f"{layer}.{name}.bias"] = (rows,)
            shapes[f"{layer}.layernorm_after.weight"] = (out,)
            shapes[f"{layer}.layernorm_after.bias"] = (out,)
            width = out
    shapes["pooler.layernorm.weight"] = (width,)
    shapes["pooler.layernorm.bias"] = (width,)
    weights = {}
    for name, shape in shapes.items():
        if name.endswith("norm_before.weight") or name.endswith(
            ("norm_after.weight", "pooler.layernorm.weight")
        ):
            value = rng.uniform(0.5, 1.5, shape)
        elif len(shape) == 1:
            value = 0.1 * rng.standard_normal(shape)
        else:  # He-scaled weights keep the random activations in range
            value = rng.standard_normal(shape) * np.sqrt(2.0 / np.prod(shape[1:]))
        weights[name] = value.astype(np.float32)
    return weights, width


def _features(dtype):
    import tensorrt as trt
    import torch

    from families.hiera.model import build_engine

    weights, width = _random_weights()
    plan = build_engine(weights, _CFG, dtype=dtype)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert engine.get_tensor_dtype("pooled_features") == trt.float32
    context = engine.create_execution_context()
    pixels = np.random.default_rng(1).standard_normal((1, 3, 64, 64)).astype(np.float32)
    source = torch.from_numpy(pixels).cuda()
    pooled = torch.empty((1, width), dtype=torch.float32, device="cuda")
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("pooled_features", pooled.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return pooled.cpu().numpy()


@covers_variant(precision="fp32")
def test_fp32_engine_runs():
    features = _features(np.float32)
    assert np.isfinite(features).all()
    assert features.std() > 0.1


@covers_variant(precision="fp16")
def test_fp16_and_fp32_engines_agree():
    fp16, fp32 = _features(np.float16), _features(np.float32)
    assert np.isfinite(fp16).all()
    np.testing.assert_allclose(fp16, fp32, atol=0.02)
