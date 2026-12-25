# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical tests for Qianfan-OCR's FP32 arithmetic inside BF16 graphs."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("kind", ["linear_bias", "narrow_linear_bias", "lm_head", "swiglu", "rotary",
                                  "attention"])
def test_bf16_keeps_the_fp32_boundary(kind):
    import tensorrt as trt
    import torch

    from families.qianfan_ocr.decoder_engine import _rotate
    from families.qianfan_ocr.graph import build_engine

    assert torch.cuda.is_available()
    if kind == "linear_bias":
        source = {"x": torch.tensor([[256, 1]], dtype=torch.bfloat16)}
        expected = torch.tensor([[1.0]], dtype=torch.bfloat16)
    elif kind == "narrow_linear_bias":
        # The BF16 product 257 rounds to 256 before the FP32 bias.
        source = {"x": torch.tensor([[256, 1]], dtype=torch.bfloat16)}
        expected = torch.tensor([[0.0]], dtype=torch.bfloat16)
    elif kind == "lm_head":
        source = {"x": torch.tensor([[256, 1]], dtype=torch.bfloat16)}
        expected = torch.tensor([[256, 257]], dtype=torch.float32)
        assert expected.bfloat16().argmax() == 0 and expected.argmax() == 1
    elif kind == "swiglu":
        gate = torch.tensor([[-9.0, -6.0, 1.25]], dtype=torch.bfloat16)
        up = torch.tensor([[16384, 4096, 13]], dtype=torch.bfloat16)
        expected = (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16()
        narrow = (gate * gate.sigmoid() * up).bfloat16()
        assert not torch.equal(narrow, expected)
        source = {"gate": gate, "up": up}
    elif kind == "rotary":
        source = {"x": torch.tensor([[[2, 2]]], dtype=torch.bfloat16),
                  "cos": torch.tensor([[[0.7071]]]), "sin": torch.tensor([[[0.7072]]])}
        first = 2 * source["cos"] - 2 * source["sin"]
        second = 2 * source["cos"] + 2 * source["sin"]
        expected = torch.cat((first, second), dim=-1).bfloat16()
        assert torch.equal(source["cos"].bfloat16(), source["sin"].bfloat16())
    else:
        query = torch.zeros((1, 1, 1, 16), dtype=torch.bfloat16)
        query[..., :2] = 1
        key = torch.zeros((1, 1, 2, 16), dtype=torch.bfloat16)
        key[..., 0] = 256
        key[..., 1, 1] = 1
        value = torch.zeros_like(key)
        value[..., 1, :] = 1
        source = {"q": query, "k": key, "v": value}
        scores = query.float() @ key.float().transpose(-1, -2) * 0.25
        expected = (scores.softmax(dim=-1) @ value.float()).bfloat16()
        assert torch.equal(scores.bfloat16()[..., 0], scores.bfloat16()[..., 1])

    def populate(net):
        inputs = {name: net.network.add_input(
            name, trt.bfloat16 if tensor.dtype == torch.bfloat16 else trt.float32, tensor.shape)
            for name, tensor in source.items()}
        if kind == "linear_bias":
            result = net.linear(inputs["x"], np.ones((1, 2), dtype=np.float32),
                                np.array([-256], dtype=np.float32))
        elif kind == "narrow_linear_bias":
            result = net.linear(inputs["x"], np.ones((1, 2), dtype=np.float32),
                                np.array([-256], dtype=np.float32), wide=False)
            products = [net.network.get_layer(i) for i in range(net.network.num_layers)
                        if net.network.get_layer(i).type == trt.LayerType.MATRIX_MULTIPLY]
            assert [layer.get_input(0).dtype for layer in products] == [trt.bfloat16]
        elif kind == "lm_head":
            result = net.linear(inputs["x"], np.array([[1, 0], [1, 1]], dtype=np.float32),
                                output_dtype=trt.float32)
        elif kind == "swiglu":
            result = net.silu_product(inputs["gate"], inputs["up"])
        elif kind == "rotary":
            result = _rotate(net, inputs["x"], inputs["cos"], inputs["sin"])
        else:
            result = net.attention(inputs["q"], inputs["k"], inputs["v"], causal=False, scale=0.25)
            layers = [net.network.get_layer(i) for i in range(net.network.num_layers)]
            # The other layers of this network are casts, a constant and a
            # scale product. Only attention takes three or more inputs.
            attention, = [layer for layer in layers if layer.num_inputs >= 3]
            assert all(attention.get_input(i).dtype == trt.float32 for i in range(3))
        result.name = "output"
        net.network.mark_output(result)

    plan = build_engine(populate, trt.bfloat16, [], verbose=False)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    buffers = {name: tensor.cuda() for name, tensor in source.items()}
    output = torch.empty_like(expected, device="cuda")
    for name, buffer in {**buffers, "output": output}.items():
        assert context.set_tensor_address(name, buffer.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
