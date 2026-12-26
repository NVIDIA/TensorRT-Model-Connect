# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU regressions for FP32 reductions, attention accumulation and the fp16 graph."""

import numpy as np
import pytest

from ..model import EncoderConfig

pytestmark = pytest.mark.trt


CONFIG = EncoderConfig(4, 1, 1, 8, 2, 8, 2, 0, 1e-12)


def _run_graph(graph_step, values, weights, precision="fp32"):
    import tensorrt as trt
    import torch

    from ..network import EncoderGraph

    config = CONFIG
    dtype = {"fp16": (trt.float16, torch.float16), "fp32": (trt.float32, torch.float32)}
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = EncoderGraph(network, config, weights, values.shape[0], precision=precision)
    input_tensor = network.add_input("input", dtype[precision][0], values.shape)
    output = graph_step(graph, input_tensor)
    output.name = "output"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    source = values.to(dtype[precision][1]).cuda()
    result = torch.empty_like(source)
    assert context.set_tensor_address("input", source.data_ptr())
    assert context.set_tensor_address("output", result.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return result.float().cpu().numpy()


@pytest.mark.parametrize(("precision", "atol"), [("fp32", 1e-6), ("fp16", 2e-3)])
def test_layer_norm_preserves_epsilon_and_wide_variance(precision, atol):
    """Half-precision epsilon would flush to zero, and squared inputs would overflow.

    The fp16 graph takes the statistics in FP32 too; only the result is rounded to fp16.
    """
    import torch

    values = torch.tensor([[0.0, 0.0, 0.0, 0.0], [900.0, -900.0, 300.0, -300.0]])
    gamma, beta = torch.ones(4), torch.tensor([0.25, 0.5, -0.125, 1.0])
    reference = torch.nn.functional.layer_norm(values, (4,), gamma, beta, 1e-12).numpy()
    actual = _run_graph(
        lambda graph, tensor: graph.norm(tensor, "norm"),
        values,
        {"norm.weight": gamma, "norm.bias": beta},
        precision,
    )
    np.testing.assert_allclose(actual, reference, atol=atol)


def test_attention_preserves_large_query_key_dot_products():
    """A BF16 score tie or FP16 score overflow would move the first token's output."""
    import torch

    values = torch.tensor([[256.0, 256.0, 0.0, 0.0], [255.984375, 256.0, 0.0, 4.0]])
    identity = torch.eye(4)
    qk = identity.clone()
    qk[3, 3] = 0.0
    weights = {
        "attention.self.query.weight": qk,
        "attention.self.query.bias": torch.zeros(4),
        "attention.self.key.weight": qk,
        "attention.self.key.bias": torch.zeros(4),
        "attention.self.value.weight": identity,
        "attention.self.value.bias": torch.zeros(4),
        "attention.output.dense.weight": identity,
        "attention.output.dense.bias": torch.zeros(4),
    }
    query = values @ qk
    reference = (torch.softmax((query @ query.T) / 2.0, dim=-1) @ values).numpy()
    actual = _run_graph(
        lambda graph, tensor: graph.attention(tensor, "attention", graph.constant([[[0.0, 0.0]]])),
        values,
        weights,
    )
    np.testing.assert_allclose(actual, reference, atol=1e-6, rtol=1e-5)


def _encoder_features(weights, ids, mask, precision):
    """Build the whole tiny encoder in ``precision`` and return its float32 features."""
    import tensorrt as trt
    import torch

    from ..network import build_plan

    plan = build_plan(CONFIG, weights, 2, verbose=False, precision=precision)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("last_hidden_state") == trt.float32
    assert engine.get_tensor_dtype("attention_mask") == trt.float32
    context = engine.create_execution_context()
    tensors = {
        "input_ids": torch.tensor(ids, dtype=torch.int32).cuda(),
        "attention_mask": torch.tensor(mask, dtype=torch.float32).reshape(1, 1, 2).cuda(),
        "last_hidden_state": torch.empty((2, CONFIG.hidden), dtype=torch.float32).cuda(),
    }
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return tensors["last_hidden_state"].cpu().numpy()


def test_fp16_encoder_matches_fp32_and_masks_padding():
    """The fp16 engine keeps the float32 IO, follows the FP32 engine, and the runtime's
    lowest-float padding mask (which becomes -inf in fp16) leaves no non-finite value."""
    import torch

    generator = torch.Generator().manual_seed(0)

    def tensor(*shape, scale=0.5):
        return torch.randn(*shape, generator=generator) * scale

    hidden, inner = CONFIG.hidden, CONFIG.intermediate
    weights = {
        "embeddings.word_embeddings.weight": tensor(CONFIG.vocab, hidden),
        "embeddings.token_type_embeddings.weight": tensor(CONFIG.type_vocab, hidden),
        "embeddings.position_embeddings.weight": tensor(CONFIG.positions, hidden),
        "encoder.ln.weight": 1 + tensor(hidden, scale=0.1),
        "encoder.ln.bias": tensor(hidden, scale=0.1),
    }
    prefix = "encoder.layer.0"
    for name in ("attention.ln", "ln"):
        weights[f"{prefix}.{name}.weight"] = 1 + tensor(hidden, scale=0.1)
        weights[f"{prefix}.{name}.bias"] = tensor(hidden, scale=0.1)
    for name, shape in (
        ("attention.self.query", (hidden, hidden)),
        ("attention.self.key", (hidden, hidden)),
        ("attention.self.value", (hidden, hidden)),
        ("attention.output.dense", (hidden, hidden)),
        ("intermediate.dense", (inner, hidden)),
        ("output.dense", (hidden, inner)),
    ):
        weights[f"{prefix}.{name}.weight"] = tensor(*shape)
        weights[f"{prefix}.{name}.bias"] = tensor(shape[0], scale=0.1)
    mask = [0.0, float(np.finfo(np.float32).min)]
    reference = _encoder_features(weights, [3, 0], mask, "fp32")
    actual = _encoder_features(weights, [3, 0], mask, "fp16")
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual[0], reference[0], atol=2e-2)
