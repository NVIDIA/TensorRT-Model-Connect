# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU test: fp16 and fp32 engines of a small random DeiT agree."""

import numpy as np
import pytest

from families.deit.config import Config
from tools.variant_coverage import covers_variant

pytestmark = [pytest.mark.gpu, pytest.mark.trt]

_CFG = Config(
    image_size=32,
    resize_size=36,
    patch_size=16,
    width=64,
    layers=2,
    heads=4,
    intermediate_size=128,
    epsilon=1e-12,
    image_mean=[0.5, 0.5, 0.5],
    image_std=[0.5, 0.5, 0.5],
    labels=["a", "b", "c"],
    vocabulary_id="",
)


def _random_weights():
    rng = np.random.default_rng(0)
    width, inner, patch, labels = _CFG.width, _CFG.intermediate_size, _CFG.patch_size, 3
    shapes = {
        "deit.embeddings.cls_token": (1, 1, width),
        "deit.embeddings.distillation_token": (1, 1, width),
        "deit.embeddings.position_embeddings": (1, _CFG.grid**2 + 2, width),
        "deit.embeddings.patch_embeddings.projection.weight": (width, 3, patch, patch),
        "deit.embeddings.patch_embeddings.projection.bias": (width,),
        "deit.layernorm.weight": (width,),
        "deit.layernorm.bias": (width,),
        "cls_classifier.weight": (labels, width),
        "cls_classifier.bias": (labels,),
        "distillation_classifier.weight": (labels, width),
        "distillation_classifier.bias": (labels,),
    }
    for index in range(_CFG.layers):
        layer = f"deit.encoder.layer.{index}"
        for name, outputs, inputs in (
            ("attention.attention.query", width, width),
            ("attention.attention.key", width, width),
            ("attention.attention.value", width, width),
            ("attention.output.dense", width, width),
            ("intermediate.dense", inner, width),
            ("output.dense", width, inner),
        ):
            shapes[f"{layer}.{name}.weight"] = (outputs, inputs)
            shapes[f"{layer}.{name}.bias"] = (outputs,)
        for name in ("layernorm_before", "layernorm_after"):
            shapes[f"{layer}.{name}.weight"] = (width,)
            shapes[f"{layer}.{name}.bias"] = (width,)
    weights = {}
    for name, shape in shapes.items():
        if name.endswith("norm_before.weight") or name.endswith(
            ("norm_after.weight", "layernorm.weight")
        ):
            value = rng.uniform(0.5, 1.5, shape)
        elif len(shape) == 1:
            value = 0.1 * rng.standard_normal(shape)
        else:  # He-scaled weights keep the random activations in range
            value = rng.standard_normal(shape) * np.sqrt(2.0 / np.prod(shape[1:]))
        weights[name] = value.astype(np.float32)
    return weights


def _run(plan, pixels):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    source = torch.from_numpy(pixels).cuda()
    logits = torch.empty((1, len(_CFG.labels)), dtype=torch.float32, device="cuda")
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert engine.get_tensor_dtype("logits") == trt.float32
    context.set_tensor_address("pixel_values", source.data_ptr())
    context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return logits.cpu().numpy()


@covers_variant(precision="fp16")
def test_fp16_and_fp32_engines_agree():
    pytest.importorskip("torch")
    from families.deit import graph

    weights = _random_weights()
    pixels = np.random.default_rng(1).standard_normal((1, 3, 32, 32)).astype(np.float32)
    logits = {
        name: _run(graph.serialize(weights, _CFG, verbose=False, dtype=dtype), pixels)
        for name, dtype in (("fp32", np.float32), ("fp16", np.float16))
    }
    assert np.isfinite(logits["fp16"]).all()
    np.testing.assert_allclose(logits["fp16"], logits["fp32"], atol=0.02)
