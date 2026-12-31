# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny-engine checks of the fp16 and FP32 graphs."""

import numpy as np
import pytest

from families.nystromformer.config import Config
from families.nystromformer.model import _build_engine
from tools.variant_coverage import covers_variant

TINY = Config(
    width=32,
    vocabulary=40,
    heads=4,
    layers=2,
    intermediate=64,
    position_table_rows=22,
    max_length=20,
    convolution=5,
    epsilon=1e-5,
)


def tiny_weights(seed=0):
    """Random weights of a 2-layer encoder with its masked-language-model head."""
    rng = np.random.default_rng(seed)
    c = TINY
    root = "nystromformer.embeddings"
    shapes = {
        root + ".word_embeddings.weight": (c.vocabulary, c.width),
        root + ".position_embeddings.weight": (c.position_table_rows, c.width),
        root + ".token_type_embeddings.weight": (2, c.width),
        "cls.predictions.transform.dense.weight": (c.width, c.width),
        "cls.predictions.transform.dense.bias": (c.width,),
        "cls.predictions.bias": (c.vocabulary,),
    }
    norms = [root + ".LayerNorm", "cls.predictions.transform.LayerNorm"]
    for layer in range(c.layers):
        prefix = f"nystromformer.encoder.layer.{layer}"
        for name in ("query", "key", "value"):
            shapes[f"{prefix}.attention.self.{name}.weight"] = (c.width, c.width)
            shapes[f"{prefix}.attention.self.{name}.bias"] = (c.width,)
        shapes[f"{prefix}.attention.self.conv.weight"] = (c.heads, 1, c.convolution, 1)
        shapes[f"{prefix}.attention.output.dense.weight"] = (c.width, c.width)
        shapes[f"{prefix}.attention.output.dense.bias"] = (c.width,)
        shapes[f"{prefix}.intermediate.dense.weight"] = (c.intermediate, c.width)
        shapes[f"{prefix}.intermediate.dense.bias"] = (c.intermediate,)
        shapes[f"{prefix}.output.dense.weight"] = (c.width, c.intermediate)
        shapes[f"{prefix}.output.dense.bias"] = (c.width,)
        norms += [f"{prefix}.attention.output.LayerNorm", f"{prefix}.output.LayerNorm"]
    weights = {
        name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for name, shape in shapes.items()
    }
    for name in norms:
        weights[name + ".weight"] = (1 + rng.standard_normal(c.width) * 0.1).astype(np.float32)
        weights[name + ".bias"] = (rng.standard_normal(c.width) * 0.1).astype(np.float32)
    return weights


def run_plan(plan, ids):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("logits") == trt.float32
    context = engine.create_execution_context()
    buffers = {
        "input_ids": torch.tensor(ids, dtype=torch.int32, device="cuda"),
        "position_ids": torch.arange(2, len(ids) + 2, dtype=torch.int32, device="cuda"),
        "logits": torch.empty((len(ids), TINY.vocabulary), device="cuda"),
    }
    for name in ("input_ids", "position_ids"):
        context.set_input_shape(name, (len(ids),))
    for name, value in buffers.items():
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["logits"].cpu().numpy()


@pytest.mark.gpu
@covers_variant(precision="fp16")
@covers_variant(precision="fp32")
def test_fp16_engine_matches_fp32_engine():
    weights = tiny_weights()
    ids = [2, 7, 11, 4, 19, 23, 5, 31, 3]
    fp32 = run_plan(_build_engine(TINY, dict(weights), precision="fp32"), ids)
    fp16 = run_plan(_build_engine(TINY, dict(weights), precision="fp16"), ids)
    assert np.isfinite(fp16).all()
    assert np.abs(fp16 - fp32).max() < 0.05
    assert (fp16.argmax(-1) == fp32.argmax(-1)).mean() >= 0.8


def test_other_precisions_are_refused():
    from families.nystromformer.graph import Graph

    with pytest.raises(ValueError, match="nystromformer builds"):
        Graph(None, tiny_weights(), TINY, "bf16")
