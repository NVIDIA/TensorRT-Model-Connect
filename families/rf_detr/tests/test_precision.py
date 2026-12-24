# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU tests: fp16 and fp32 engines of a small random RF-DETR backbone agree."""

import numpy as np
import pytest

from families.rf_detr.model import build_engine

WIDTH, HEADS, LAYERS = 64, 4, 4
CFG = dict(
    hidden_size=WIDTH,
    num_attention_heads=HEADS,
    num_hidden_layers=LAYERS,
    input_size=560,
    patch_size=14,
    num_windows=4,
    layer_norm_eps=1e-6,
    out_indices=[1, 2, 3, 4],
    window_block_indexes=[0, 2],
)


def random_weights(seed=0):
    rng = np.random.default_rng(seed)

    def normal(*shape, scale=0.05):
        return (scale * rng.standard_normal(shape)).astype(np.float32)

    weights = {
        "embeddings.patch_embeddings.projection.weight": normal(WIDTH, 3, 14, 14),
        "embeddings.patch_embeddings.projection.bias": normal(WIDTH),
        "embeddings.position_embeddings": normal(1, 37 * 37 + 1, WIDTH),
        "embeddings.cls_token": normal(1, 1, WIDTH),
        "layernorm.weight": 1 + normal(WIDTH),
        "layernorm.bias": normal(WIDTH),
    }
    for index in range(LAYERS):
        prefix = f"encoder.layer.{index}"
        for name, (rows, cols) in {
            "attention.attention.query": (WIDTH, WIDTH),
            "attention.attention.key": (WIDTH, WIDTH),
            "attention.attention.value": (WIDTH, WIDTH),
            "attention.output.dense": (WIDTH, WIDTH),
            "mlp.fc1": (4 * WIDTH, WIDTH),
            "mlp.fc2": (WIDTH, 4 * WIDTH),
        }.items():
            weights[f"{prefix}.{name}.weight"] = normal(rows, cols, scale=cols**-0.5)
            weights[f"{prefix}.{name}.bias"] = normal(rows)
        for norm in ("norm1", "norm2"):
            weights[f"{prefix}.{norm}.weight"] = 1 + normal(WIDTH)
            weights[f"{prefix}.{norm}.bias"] = normal(WIDTH)
        for scale in ("layer_scale1", "layer_scale2"):
            weights[f"{prefix}.{scale}.lambda1"] = np.full(WIDTH, 0.5, dtype=np.float32)
    return weights


def run_engine(plan, pixels):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    buffers = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        assert engine.get_tensor_dtype(name) == trt.float32, name
        buffers[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        context.set_tensor_address(name, buffers[name].data_ptr())
    buffers["pixel_values"].copy_(torch.from_numpy(pixels))
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return {name: value.cpu().numpy() for name, value in buffers.items() if name != "pixel_values"}


def cosine(left, right):
    return float(
        np.dot(left.ravel(), right.ravel()) / (np.linalg.norm(left) * np.linalg.norm(right))
    )


@pytest.mark.gpu
def test_fp16_and_fp32_engines_agree():
    pytest.importorskip("torch")
    weights = random_weights()
    pixels = np.random.default_rng(1).standard_normal((1, 3, 560, 560)).astype(np.float32)
    fp32 = run_engine(build_engine(weights, CFG, precision="fp32"), pixels)
    fp16 = run_engine(build_engine(weights, CFG, precision="fp16"), pixels)
    assert sorted(fp16) == ["stage1", "stage2", "stage3", "stage4"]
    for name, value in fp16.items():
        assert value.shape == (1, WIDTH, 40, 40)
        assert np.isfinite(value).all()
        assert cosine(value, fp32[name]) > 0.999


def test_unknown_precision_is_refused():
    with pytest.raises(NotImplementedError, match="fp16 or fp32"):
        build_engine({}, CFG, precision="bf16")
