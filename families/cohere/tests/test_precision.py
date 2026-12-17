# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny random Cohere decoder: TensorRT prefill and decode against Transformers."""

import numpy as np
import pytest

TINY = {
    "model_type": "cohere",
    "architectures": ["CohereForCausalLM"],
    "vocab_size": 300,
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
    "layer_norm_eps": 1e-5,
    "logit_scale": 0.0625,
    "rope_theta": 10000.0,
    "bos_token_id": 5,
    "eos_token_id": 7,
    "pad_token_id": 0,
}


@pytest.mark.trt
def test_tiny_cohere_engine_matches_transformers_prefill_and_decode(tmp_path):
    import tensorrt as trt
    import torch
    from transformers import CohereConfig, CohereForCausalLM

    from families.cohere.config import load_config
    from families.cohere.graph import build_engine
    from families.cohere.weights import load_weights

    assert torch.cuda.is_available()
    torch.manual_seed(0)
    model = CohereForCausalLM(CohereConfig(**TINY))
    with torch.no_grad():
        # Visible norm weights and residual-scale projections exercise every term.
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.2 if parameter.ndim > 1 else 1.0)
    model = model.to(torch.float16)
    model.save_pretrained(tmp_path)
    config = load_config(tmp_path)
    capacity = 48
    weights = load_weights(tmp_path, config)
    plan = build_engine(config, weights, max_cache_length=capacity, verbose=False)

    ids = [5, 17, 250, 3, 99, 42, 42, 7, 120, 64, 11]
    prefix, next_token = ids[:-1], ids[-1]
    reference = model.float().cuda().eval()
    with torch.inference_mode():
        expected = reference(torch.tensor([ids], device="cuda")).logits[0].float()

    logger = trt.Logger(trt.Logger.WARNING)
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    assert engine is not None and engine.num_optimization_profiles == 2
    stream = torch.cuda.current_stream().cuda_stream
    shape = (1, config.num_key_value_heads, capacity, config.head_dim)
    caches = {
        f"cache_{kind}_{layer}": torch.zeros(shape, dtype=torch.float16, device="cuda")
        for layer in range(config.num_hidden_layers)
        for kind in "kv"
    }
    logits = torch.empty((1, config.vocab_size), dtype=torch.float32, device="cuda")

    def run(profile, tokens, start):
        context = engine.create_execution_context()
        assert context.set_optimization_profile_async(profile, stream)
        count = len(tokens)
        rows = start + count
        inputs = {
            "token_id": torch.tensor(tokens, dtype=torch.int32, device="cuda"),
            "position_id": torch.arange(start, rows, dtype=torch.int32, device="cuda"),
            "cache_write_indices": torch.tensor([start], dtype=torch.int32, device="cuda"),
            "key_value_lengths": torch.tensor([rows], dtype=torch.int32, device="cuda"),
            "key_positions": torch.arange(rows, dtype=torch.int32, device="cuda"),
        }
        for name, tensor in inputs.items():
            assert context.set_input_shape(name, tuple(tensor.shape))
            assert context.set_tensor_address(name, tensor.data_ptr())
        for name, cache in caches.items():
            assert context.set_tensor_address(name, cache.data_ptr())
            assert context.set_tensor_address(name.replace("cache", "present"), cache.data_ptr())
        assert context.set_tensor_address("logits", logits.data_ptr())
        assert context.execute_async_v3(stream)
        torch.cuda.synchronize()
        return logits[0].clone()

    prefill = run(0, prefix, 0)
    decode = run(1, [next_token], len(prefix))
    for actual, row in ((prefill, len(prefix) - 1), (decode, len(ids) - 1)):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected[row], rtol=0, atol=2e-3)
        assert int(actual.argmax()) == int(expected[row].argmax())
    # The parity is not trivial: the logits spread far beyond the tolerance.
    assert float(expected.std()) > 0.1
    # Only the rows of the processed tokens were written in place.
    written = caches["cache_k_0"][0].float().abs().sum(dim=(0, 2)).cpu().numpy()
    assert np.all(written[: len(ids)] > 0) and np.all(written[len(ids) :] == 0)
