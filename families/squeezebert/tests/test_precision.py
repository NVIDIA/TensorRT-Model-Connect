# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from families.squeezebert.config import Config

pytestmark = [pytest.mark.trt, pytest.mark.gpu]


def _run(build, inputs, output_shape):
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    tensors = {
        name: network.add_input(
            name, trt.bool if value.dtype == torch.bool else trt.float32, tuple(value.shape)
        )
        for name, value in inputs.items()
    }
    result = build(network, tensors)
    result.name = "output"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    output = torch.empty(output_shape, device="cuda")
    bindings = {name: value.cuda().contiguous() for name, value in inputs.items()}
    bindings["output"] = output
    for name, value in bindings.items():
        assert context.set_tensor_address(name, value.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output.cpu()


@pytest.mark.parametrize("spread", [2.0, 1024.0])
def test_layer_norm_keeps_large_residual_differences(spread):
    import torch

    from families.squeezebert.encoder import Encoder

    channels = 768
    hidden = torch.full((channels, 2), 2048.0)
    hidden[::2] += spread
    weights = {"norm.weight": np.ones(channels), "norm.bias": np.zeros(channels)}
    # Use a double-precision oracle for the large-offset cancellation case.
    expected = torch.nn.functional.layer_norm(hidden.T.double(), (channels,), eps=1e-12).T.float()
    if spread == 2.0:
        assert hidden.bfloat16().unique().numel() == 1
    else:
        centered = hidden.half() - hidden.half().mean(dim=0)
        assert not centered.square().isfinite().all()

    def build(network, tensors):
        return Encoder(network, Config(), weights, 2).norm(tensors["hidden"], "norm", 1e-12)

    torch.testing.assert_close(_run(build, {"hidden": hidden}, tuple(hidden.shape)), expected)


def test_attention_scales_large_dot_products_before_softmax():
    import torch

    from families.squeezebert.encoder import Encoder

    config = Config.from_dict(
        {
            "model_type": "squeezebert",
            "hidden_size": 64,
            "embedding_size": 64,
            "num_attention_heads": 1,
        }
    )
    query = torch.full((1, 64, 3), 256.0)
    keys = torch.full((1, 64, 3), 256.0)
    keys[0, 0, 1] += 1.0 / 32.0
    keys[..., 2] += 1.0
    values = torch.tensor([0.0, 1.0, 50.0]).reshape(1, 1, 3).expand(1, 64, 3)
    mask = torch.tensor([[[True, True, False]]])
    assert not torch.matmul(query.half().transpose(-2, -1), keys.half()).isfinite().all()

    raw = query.double().transpose(-2, -1) @ keys.double()
    scores = (raw / 8).masked_fill(~mask, float("-inf"))
    expected = (values.double() @ scores.softmax(dim=-1).transpose(-2, -1))[0].float()
    for wrong_scores in (raw.masked_fill(~mask, float("-inf")), raw / 8):
        wrong_output = (values.double() @ wrong_scores.softmax(dim=-1).transpose(-2, -1))[0]
        assert torch.max(torch.abs(wrong_output - expected)) > 0.25

    def build(network, tensors):
        encoder = Encoder(network, config, {}, 3)
        return encoder.attention_context(
            tensors["query"], tensors["keys"], tensors["values"], tensors["mask"], 64
        )

    torch.testing.assert_close(
        _run(build, {"query": query, "keys": keys, "values": values, "mask": mask}, (64, 3)),
        expected,
    )
