# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny-engine checks of the fp16 and FP32 graphs."""

import numpy as np
import pytest

from families.xlm.model import build_engine
from tools.variant_coverage import covers_variant

TINY = {
    "hidden_size": 32,
    "num_attention_heads": 4,
    "num_hidden_layers": 2,
    "vocab_size": 40,
    "max_position_embeddings": 24,
    "max_sequence_length": 16,
    "layer_norm_eps": 1e-12,
}


def tiny_weights(seed=0):
    """Random weights of a 2-layer encoder with its vocabulary head."""
    rng = np.random.default_rng(seed)
    width, inner = TINY["hidden_size"], 4 * TINY["hidden_size"]
    shapes = {
        "transformer.embeddings.weight": (TINY["vocab_size"], width),
        "transformer.position_embeddings.weight": (TINY["max_position_embeddings"], width),
        "pred_layer.proj.weight": (TINY["vocab_size"], width),
        "pred_layer.proj.bias": (TINY["vocab_size"],),
    }
    norms = ["transformer.layer_norm_emb"]
    for layer in range(TINY["num_hidden_layers"]):
        for name in ("q_lin", "k_lin", "v_lin", "out_lin"):
            shapes[f"transformer.attentions.{layer}.{name}.weight"] = (width, width)
            shapes[f"transformer.attentions.{layer}.{name}.bias"] = (width,)
        shapes[f"transformer.ffns.{layer}.lin1.weight"] = (inner, width)
        shapes[f"transformer.ffns.{layer}.lin1.bias"] = (inner,)
        shapes[f"transformer.ffns.{layer}.lin2.weight"] = (width, inner)
        shapes[f"transformer.ffns.{layer}.lin2.bias"] = (width,)
        norms += [f"transformer.layer_norm1.{layer}", f"transformer.layer_norm2.{layer}"]
    weights = {
        name: (rng.standard_normal(shape) * 0.2).astype(np.float32)
        for name, shape in shapes.items()
    }
    for name in norms:
        weights[name + ".weight"] = (1 + rng.standard_normal(width) * 0.1).astype(np.float32)
        weights[name + ".bias"] = (rng.standard_normal(width) * 0.1).astype(np.float32)
    return weights


def run_plan(plan, ids):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("logits") == trt.float32
    context = engine.create_execution_context()
    buffers = {
        "input_ids": torch.tensor([ids], dtype=torch.int32, device="cuda"),
        "position_ids": torch.arange(len(ids), dtype=torch.int32, device="cuda")[None],
        "logits": torch.empty((1, len(ids), TINY["vocab_size"]), device="cuda"),
    }
    for name in ("input_ids", "position_ids"):
        context.set_input_shape(name, (1, len(ids)))
    for name, value in buffers.items():
        context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["logits"][0].cpu().numpy()


@pytest.mark.gpu
@covers_variant(precision="fp16")
@covers_variant(precision="fp32")
def test_fp16_engine_matches_fp32_engine():
    weights = tiny_weights()
    ids = [1, 7, 11, 5, 19, 23, 5, 31, 1]
    fp32 = run_plan(build_engine(weights, TINY, precision="fp32"), ids)
    fp16 = run_plan(build_engine(weights, TINY, precision="fp16"), ids)
    assert np.isfinite(fp16).all()
    assert np.abs(fp16 - fp32).max() < 0.05
    assert (fp16.argmax(-1) == fp32.argmax(-1)).mean() >= 0.8


def test_other_precisions_are_refused():
    with pytest.raises(ValueError, match="xlm builds"):
        build_engine(tiny_weights(), TINY, precision="bf16")
