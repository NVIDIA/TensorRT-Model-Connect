# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU test: fp16 and fp32 engines of a small random Perceiver match PyTorch."""

import numpy as np
import pytest

from families.perceiver.model import build_engine

_CONFIG = dict(
    num_latents=8,
    d_latents=64,
    d_model=32,
    num_blocks=1,
    num_self_attends_per_block=2,
    num_self_attention_heads=2,
    num_cross_attention_heads=2,
    qk_channels=32,
    v_channels=64,
    cross_attention_widening_factor=1,
    self_attention_widening_factor=1,
    vocab_size=262,
    max_position_embeddings=16,
    hidden_act="gelu",
    use_query_residual=True,
)


def _reference():
    import torch
    from transformers import PerceiverConfig, PerceiverForMaskedLM

    torch.manual_seed(0)
    model = PerceiverForMaskedLM(PerceiverConfig(**_CONFIG)).eval()
    with torch.no_grad():  # larger than the default init so every block matters
        for parameter in model.parameters():
            if parameter.dim() > 1:
                parameter.normal_(0.0, 0.1)
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    return model, weights


def _run(plan, ids, selected):
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    assert engine.get_tensor_dtype("logits") == trt.float32
    context = engine.create_execution_context()
    buffers = {
        "input_ids": torch.tensor([ids], dtype=torch.int32, device="cuda"),
        "position_ids": torch.arange(len(ids), dtype=torch.int32, device="cuda")[None],
        "decode_positions": torch.tensor([selected], dtype=torch.int32, device="cuda"),
    }
    for name, tensor in buffers.items():
        context.set_input_shape(name, tuple(tensor.shape))
    buffers["logits"] = torch.empty((1, len(selected), 262), dtype=torch.float32, device="cuda")
    for name, tensor in buffers.items():
        context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.Stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return buffers["logits"].cpu().numpy()[0]


@pytest.mark.gpu
def test_fp16_and_fp32_engines_match_pytorch():
    torch = pytest.importorskip("torch")
    model, weights = _reference()
    ids = [4, 3, 80, 101, 3, 114, 99, 3, 105, 118, 5]
    selected = [index for index, token in enumerate(ids) if token == 3]
    with torch.inference_mode():
        inputs = torch.tensor([ids])
        expected = model(inputs=inputs, attention_mask=torch.ones_like(inputs)).logits[0]
    expected = expected[selected].numpy()
    cfg = dict(_CONFIG, max_sequence_length=16)
    for precision, atol in (("fp32", 1e-3), ("fp16", 0.05)):
        actual = _run(build_engine(weights, cfg, precision=precision), ids, selected)
        assert np.isfinite(actual).all(), precision
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, err_msg=precision)
        assert (actual.argmax(-1) == expected.argmax(-1)).all(), precision


def test_unknown_engine_precision_is_rejected():
    with pytest.raises(ValueError, match="fp16 or fp32"):
        build_engine({}, dict(_CONFIG, max_sequence_length=16), precision="bf16")
