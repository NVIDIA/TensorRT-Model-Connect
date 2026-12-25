# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare learned positions, every cache tensor, and all decoder logits."""

# Largest error relative to max(1, largest reference value), per precision.
TOLERANCE = {"fp16": 1e-2, "bf16": 5e-2}


def _close(observed, expected, precision):
    import torch

    if precision == "fp32":
        torch.testing.assert_close(observed, expected, rtol=5e-5, atol=5e-5)
    else:
        error = float((observed - expected).abs().max()) / max(1.0, float(expected.abs().max()))
        assert error <= TOLERANCE[precision], (precision, error)


def check_cached_decoder(precision="fp32"):
    """Build the small decoder in ``precision`` and compare every step with FP32 Transformers."""
    import torch
    import tensorrt as trt
    from transformers import BioGptConfig, BioGptForCausalLM
    from families.biogpt.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2047)
    config = BioGptConfig(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=83,
        max_position_embeddings=32,
        layer_norm_eps=1e-12,
        attn_implementation="eager",
    )
    model = BioGptForCausalLM(config).eval()
    assert model.biogpt.layers[0].self_attn_layer_norm.eps == 1e-5
    weights = {name: value.detach().numpy() for name, value in model.state_dict().items()}
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(
        compile_engine(config.to_dict(), weights, 16, precision=precision)
    )
    assert engine is not None
    context = engine.create_execution_context()
    model.cuda()
    with torch.inference_mode():
        for sequence in ([2, 7, 11, 19, 31, 5], [2, 37, 41, 43, 47, 53], [2, 7, 11, 19, 31, 5]):
            cache = {
                f"past_{kind}_{layer}": torch.zeros(16, 32, device="cuda")
                for layer in range(2)
                for kind in ("k", "v")
            }
            for position, token in enumerate(sequence):
                ids = torch.tensor([sequence[: position + 1]], device="cuda")
                expected = model(ids, attention_mask=torch.ones_like(ids), use_cache=True)
                tensors = {
                    "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
                    "position": torch.tensor([position], dtype=torch.int32, device="cuda"),
                    **cache,
                }
                for index in range(engine.num_io_tensors):
                    name = engine.get_tensor_name(index)
                    if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                        tensors[name] = torch.empty(
                            tuple(engine.get_tensor_shape(name)), device="cuda"
                        )
                for name, value in tensors.items():
                    assert context.set_tensor_address(name, value.data_ptr())
                assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()
                _close(tensors["logits"], expected.logits[:, -1], precision)
                for layer in range(2):
                    upstream = expected.past_key_values.layers[layer]
                    for kind, values in (("k", upstream.keys), ("v", upstream.values)):
                        observed = tensors[f"present_{kind}_{layer}"]
                        reference = values[0].transpose(0, 1).reshape(position + 1, 32)
                        _close(observed[: position + 1], reference, precision)
                        assert torch.count_nonzero(observed[position + 1 :]) == 0
                        cache[f"past_{kind}_{layer}"] = observed
