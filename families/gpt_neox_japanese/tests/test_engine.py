# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small random GPT-NeoX Japanese backbone through the engine against Transformers FP32."""

import numpy as np
import pytest


def _reference_model(torch):
    from transformers import GPTNeoXJapaneseConfig, GPTNeoXJapaneseModel

    torch.manual_seed(0)
    config = GPTNeoXJapaneseConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_multiple_size=4,
        hidden_act="gelu",
        rotary_pct=1.0,
        rotary_emb_base=10000,
        max_position_embeddings=64,
        layer_norm_eps=1e-5,
    )
    model = GPTNeoXJapaneseModel(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.05)
        for layer in model.layers:
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.weight.add_(1.0)
        model.final_layer_norm.weight.add_(1.0)
    return model


def _engine_features(trt, torch, plan, ids):
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    tokens = torch.tensor([ids], dtype=torch.int32, device="cuda")
    positions = torch.arange(len(ids), dtype=torch.int32, device="cuda")
    output = torch.empty((1, len(ids), 128), dtype=torch.float32, device="cuda")
    context.set_input_shape("input_ids", tuple(tokens.shape))
    context.set_input_shape("position_ids", tuple(positions.shape))
    for name, tensor in (
        ("input_ids", tokens),
        ("position_ids", positions),
        ("last_hidden_state", output),
    ):
        assert context.set_tensor_address(name, tensor.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return output[0].cpu().numpy()


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize(
    ("precision", "atol", "cosine_min"), [("fp32", 1e-4, 0.999999), ("fp16", 5e-2, 0.9999)]
)
def test_small_backbone_matches_transformers(precision, atol, cosine_min):
    import tensorrt as trt
    import torch

    from families.gpt_neox_japanese.model import build_engine

    assert torch.cuda.is_available(), "the engine test requires a CUDA GPU"
    model = _reference_model(torch)
    weights = {key: value.float().numpy() for key, value in model.state_dict().items()}
    cfg = dict(
        model.config.to_dict(),
        max_sequence_length=32,
        num_key_value_heads=4,
        rope_theta=10000,
    )
    plan = build_engine(weights, cfg, precision=precision)
    for ids in ([5], [3, 255, 0, 17, 42, 9, 128], list(range(1, 33))):
        with torch.inference_mode():
            expected = model(input_ids=torch.tensor([ids])).last_hidden_state[0].numpy()
        actual = _engine_features(trt, torch, plan, ids)
        assert np.isfinite(actual).all()
        cosine = (actual * expected).sum(-1) / (
            np.linalg.norm(actual, axis=-1) * np.linalg.norm(expected, axis=-1)
        )
        assert cosine.min() >= cosine_min, (precision, len(ids), cosine.min())
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def test_unknown_precision_is_rejected():
    from families.gpt_neox_japanese.model import build_engine

    with pytest.raises(ValueError, match="fp16 or fp32"):
        build_engine({}, {}, precision="bf16")
