# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check cached GQA logits and states with non-unit MuP scales and post norms."""


def check_cached_decoder():
    import tensorrt as trt
    import torch
    from transformers import HyperCLOVAXConfig, HyperCLOVAXForCausalLM
    from families.hyperclovax.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2045)
    config = HyperCLOVAXConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64, max_position_embeddings=16,
        use_post_norm=True, bos_token_id=1, eos_token_id=2, pad_token_id=0, embedding_multiplier=3.0, attention_multiplier=0.13,
        residual_multiplier=0.7, logits_scaling=0.25, attn_implementation="eager")
    reference = HyperCLOVAXForCausalLM(config).eval()
    weights = {name: value.numpy() for name, value in reference.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, 8))
    assert engine is not None
    context = engine.create_execution_context()
    reference.cuda()
    cache = {f"past_{component}_{layer}": torch.zeros(8, 16, device="cuda")
             for layer in range(2) for component in ("k", "v")}
    sequence = [1, 5, 7, 9, 11, 13, 17, 19]
    for position, token in enumerate(sequence):
        inputs = {**cache, "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
                  "position": torch.tensor([position], dtype=torch.int32, device="cuda")}
        outputs = {engine.get_tensor_name(i): torch.empty(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))),
                   dtype=torch.float32, device="cuda") for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            expected = reference(torch.tensor([sequence[:position + 1]], device="cuda"), use_cache=True)
        torch.testing.assert_close(outputs["logits"], expected.logits[:, -1], atol=5e-5, rtol=5e-5)
        for layer in range(2):
            for component, field in (("k", "keys"), ("v", "values")):
                state = getattr(expected.past_key_values.layers[layer], field)[0].transpose(0, 1).reshape(position + 1, 16)
                torch.testing.assert_close(outputs[f"present_{component}_{layer}"][:position + 1], state,
                                           atol=5e-5, rtol=5e-5)
        cache = {name.replace("present_", "past_"): value for name, value in outputs.items() if name.startswith("present_")}
