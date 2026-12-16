# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.recurrent_gemma.config import GemmaConfig


pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _evaluate(inputs, weights, operation):
    import tensorrt as trt
    import torch

    from families.recurrent_gemma.graph import StepGraph

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    cfg = GemmaConfig.parse(
        {
            "model_type": "recurrent_gemma",
            "hidden_size": 4,
            "num_attention_heads": 1,
            "num_hidden_layers": 3,
            "conv1d_width": 3,
        }
    )
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.clear_flag(trt.BuilderFlag.TF32)
    graph = StepGraph(
        network,
        cfg,
        {name: torch.tensor(value, dtype=torch.bfloat16) for name, value in weights.items()},
        16,
    )
    dtypes = {"bf16": (trt.bfloat16, torch.bfloat16), "fp32": (trt.float32, torch.float32)}
    feed = {}
    nodes = []
    for name, content, precision in inputs:
        trt_type, torch_type = dtypes[precision]
        tensor = torch.tensor(content, device="cuda", dtype=torch_type)
        feed[name] = tensor
        nodes.append(network.add_input(name, trt_type, tuple(tensor.shape)))
    result = graph.cast(operation(graph, *nodes), trt.float32)
    graph.output(result, "result")
    plan = builder.build_serialized_network(network, settings)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    output = torch.empty(tuple(result.shape), dtype=torch.float32, device="cuda")
    for name, tensor in {**feed, "result": output}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return output.cpu().tolist()


def test_rms_norm_keeps_large_finite_bfloat16_activations():
    actual = _evaluate(
        [("input", [[2.0**100, 0.0, 0.0, 0.0]], "bf16")],
        {"gain": [0.0, 0.0, 0.0, 0.0]},
        lambda graph, value: graph.rms(value, "gain"),
    )
    assert actual == [[2.0, 0.0, 0.0, 0.0]]


def test_convolution_preserves_product_residual_before_rounding():
    actual = _evaluate(
        [
            ("current", [[-256.0, 0.0, 0.0, 0.0]], "bf16"),
            ("history", [[255.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], "bf16"),
        ],
        {
            "conv.weight": [
                [[1.0078125, 1.0, 1.0]],
                [[0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0]],
            ],
            "conv.bias": [0.0, 0.0, 0.0, 0.0],
        },
        lambda graph, current, history: graph.convolution(current, history, "conv")[0],
    )
    assert actual == [[0.9921875, 0.0, 0.0, 0.0]]


def test_recurrence_complement_uses_stable_small_signal():
    import math

    logs = [-1e-9, -1e-6, -0.001, -10.0]
    actual = _evaluate(
        [("log_values", [logs], "fp32")],
        {},
        lambda graph, value: graph.decay_complement(value),
    )
    assert actual[0] == pytest.approx([-math.expm1(x) for x in logs], rel=1e-6, abs=0)


def test_recurrent_state_keeps_sub_bfloat16_update():
    import math

    prefix = "lru"
    zeros = [[0.0] * 4]
    weights = {f"{prefix}.recurrent_param": [-8.0] * 4}
    for gate in ("input_gate", "recurrent_gate"):
        weights[f"{prefix}.{gate}_bias"] = zeros
        weights[f"{prefix}.{gate}_weight"] = [zeros * 4]

    def recur(graph, value, old):
        from tensorrt import ElementWiseOperation

        initial = graph.ew(graph.constant([[0]]), graph.constant([[1]]), ElementWiseOperation.EQUAL)
        return graph.recurrence(value, old, initial, prefix)

    actual = _evaluate(
        [("value", [[1.0] * 4], "fp32"), ("previous", [[1024.0] * 4], "fp32")],
        weights,
        recur,
    )
    log_decay = -4 * math.log1p(math.exp(-8))
    expected = 1024 * math.exp(log_decay) + 0.5 * math.sqrt(-math.expm1(2 * log_decay))
    assert actual[0] == pytest.approx([expected] * 4, rel=2e-7)
