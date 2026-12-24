# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small random BigBirdPegasus encoder in every build precision against Transformers FP32."""

import json

import pytest

# Largest feature error relative to the largest reference feature, per precision.
TOLERANCE = {"fp32": 1e-4, "fp16": 1e-2, "bf16": 5e-2}


def small_encoder_error(tmp_path, precision, quant_ctx_factory=None):
    """Build a small random encoder engine and return its relative error on 16 tokens.

    ``quant_ctx_factory(reference, weights, cfg)`` returns a quantization context, or None.
    """
    import tensorrt as trt
    import torch
    from transformers import BigBirdPegasusConfig, BigBirdPegasusForConditionalGeneration

    from families.bigbird_pegasus.model import build_engine, resolve

    torch.manual_seed(2027)
    config = BigBirdPegasusConfig(
        vocab_size=96,
        d_model=64,
        encoder_layers=2,
        decoder_layers=1,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        max_position_embeddings=64,
        block_size=4,
        num_random_blocks=1,
        use_bias=False,
        activation_function="gelu_new",
        attention_type="block_sparse",
        scale_embedding=True,
    )
    config.architectures = ["BigBirdPegasusForConditionalGeneration"]
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    reference = BigBirdPegasusForConditionalGeneration(config).eval()
    cfg = resolve(tmp_path, 16)
    weights = {name: value.float().numpy() for name, value in reference.state_dict().items()}
    quant_ctx = quant_ctx_factory(reference, weights, cfg) if quant_ctx_factory else None
    kwargs = {} if quant_ctx is None else {"quant_ctx": quant_ctx}
    plan = build_engine(weights, cfg, precision=precision, **kwargs)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    ids = torch.tensor(
        [[3, 17, 0, 95, 42, 8, 8, 61, 5, 33, 72, 1, 14, 90, 27, 2]], dtype=torch.int32
    )
    inputs = {
        "input_ids": ids.cuda(),
        "position_ids": torch.arange(16, dtype=torch.int32)[None].cuda(),
    }
    output = torch.empty(1, 16, 64, device="cuda")
    for name, tensor in inputs.items():
        assert context.set_input_shape(name, tuple(tensor.shape))
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.set_tensor_address("last_hidden_state", output.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    with torch.inference_mode():
        expected = reference.get_encoder()(
            input_ids=ids.long(), attention_mask=torch.ones_like(ids)
        ).last_hidden_state
    actual = output.cpu()
    assert torch.isfinite(actual).all(), precision
    return float((actual - expected).abs().max() / expected.abs().max())


@pytest.mark.parametrize("precision", sorted(TOLERANCE))
def test_small_encoder_matches_reference(tmp_path, precision):
    error = small_encoder_error(tmp_path, precision)
    assert error <= TOLERANCE[precision], (precision, error)
