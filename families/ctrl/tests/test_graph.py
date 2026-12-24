# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A small random CTRL decoder in every build precision against Transformers FP32."""

import pytest

# Largest logit error relative to max(1, largest reference logit), per precision.
TOLERANCE = {"fp32": 1e-4, "fp16": 1e-2, "bf16": 5e-2}


def small_decoder(precision, quant_ctx_factory=None):
    """Build a small random CTRL engine; return the per-step relative logit errors.

    The prompt is prefilled in one launch (profile 0), then every further token is decoded
    one at a time (profile 1); each step is compared with a full-prefix Transformers forward.
    ``quant_ctx_factory(reference, weights)`` returns a quantization context, or None.
    """
    import tensorrt as trt
    import torch
    from transformers import CTRLConfig, CTRLLMHeadModel

    from families.ctrl.config import parse_config
    from families.ctrl.graph import build_engine

    torch.manual_seed(2027)
    raw = {
        "model_type": "ctrl",
        "vocab_size": 64,
        "n_embd": 64,
        "n_head": 4,
        "dff": 128,
        "n_layer": 2,
        "n_positions": 16,
    }
    reference = CTRLLMHeadModel(CTRLConfig(**raw)).eval()
    config = parse_config(raw, None)
    weights = {
        name: value.numpy()
        for name, value in reference.state_dict().items()
        if name != "lm_head.weight"
    }
    quant_ctx = quant_ctx_factory(reference, weights) if quant_ctx_factory else None
    capacity, sequence, prompt = 12, [5, 7, 9, 11, 13, 17, 19, 23, 29, 31], 4
    plan = build_engine(
        config,
        weights,
        max_cache_length=capacity,
        verbose=False,
        precision=precision,
        quant_ctx=quant_ctx,
    )
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    contexts = [engine.create_execution_context() for _ in range(2)]
    stream = torch.cuda.current_stream().cuda_stream
    contexts[1].set_optimization_profile_async(1, stream)
    caches = {
        f"{kind}_{index}": torch.zeros(1, 4, capacity, 16, device="cuda")
        for index in range(2)
        for kind in ("k", "v")
    }
    logits = torch.zeros(1, 64, device="cuda")
    errors = []
    start = 0
    while start < len(sequence):
        count = prompt if start == 0 else 1
        context = contexts[0 if start == 0 else 1]
        inputs = {
            "token_id": torch.tensor(
                sequence[start : start + count], dtype=torch.int32, device="cuda"
            ),
            "position_id": torch.arange(start, start + count, dtype=torch.int32, device="cuda"),
            "cache_write_indices": torch.tensor([start], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor([start + count], dtype=torch.int32, device="cuda"),
            "key_positions": torch.arange(start + count, dtype=torch.int32, device="cuda"),
        }
        for name, tensor in inputs.items():
            if name in ("token_id", "position_id", "key_positions"):
                assert context.set_input_shape(name, tuple(tensor.shape))
            assert context.set_tensor_address(name, tensor.data_ptr())
        for name, tensor in caches.items():
            assert context.set_tensor_address("cache_" + name, tensor.data_ptr())
            assert context.set_tensor_address("present_" + name, tensor.data_ptr())
        assert context.set_tensor_address("logits", logits.data_ptr())
        assert context.execute_async_v3(stream)
        torch.cuda.synchronize()
        start += count
        with torch.inference_mode():
            expected = reference(torch.tensor([sequence[:start]]), use_cache=False).logits[0, -1]
        actual = logits[0].cpu()
        assert torch.isfinite(actual).all(), (precision, start)
        errors.append(
            float((actual - expected).abs().max()) / max(1.0, float(expected.abs().max()))
        )
    return errors


@pytest.mark.parametrize("precision", sorted(TOLERANCE))
def test_small_decoder_matches_reference(precision):
    errors = small_decoder(precision)
    assert max(errors) <= TOLERANCE[precision], (precision, errors)


def test_build_rejects_unknown_precision(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.ctrl.model import build

    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "ctrl", "text_continuation", "int8")
    with pytest.raises(ValueError, match="fp16, bf16 or fp32"):
        build(request, None)
