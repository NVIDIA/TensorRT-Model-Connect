# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the full vision path, visual prefix states, and every cached text step."""


def check_math():
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import GitConfig, GitForCausalLM, GitVisionConfig
    from families.git.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2042)
    vision = GitVisionConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                             num_attention_heads=2, image_size=8, patch_size=4)
    config = GitConfig(vision_config=vision.to_dict(), hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, vocab_size=64, max_position_embeddings=16,
        bos_token_id=1, eos_token_id=2, pad_token_id=0, attn_implementation="eager")
    reference = GitForCausalLM(config).eval()
    weights = {name: value.numpy() for name, value in reference.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {name: runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, 8, name))
               for name in ("vision", "prefill", "decoder")}
    assert all(engine is not None for engine in engines.values())
    contexts = {name: engine.create_execution_context() for name, engine in engines.items()}

    def run(component, inputs):
        engine, context = engines[component], contexts[component]
        outputs = {engine.get_tensor_name(i): torch.empty(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))),
                   device="cuda", dtype=torch.float32) for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    reference.cuda()
    pixels = torch.from_numpy(np.random.default_rng(2043).normal(0, 0.4, (1, 3, 8, 8)).astype(np.float32)).cuda()
    actual_vision = run("vision", {"pixel_values": pixels})["visual_features"]
    with torch.inference_mode():
        expected_vision = reference.git.visual_projection(reference.git.image_encoder(pixels).last_hidden_state)
        expected_prefix = reference.git.encoder(expected_vision, use_cache=False, return_dict=True).last_hidden_state[0]
    torch.testing.assert_close(actual_vision, expected_vision[0], atol=5e-5, rtol=5e-5)
    prefix = run("prefill", {"visual_features": actual_vision})
    torch.testing.assert_close(prefix["visual_hidden_states"], expected_prefix, atol=5e-5, rtol=5e-5)
    cache = {}
    for layer in range(2):
        for component in ("k", "v"):
            value = torch.zeros(13, 32, device="cuda")
            value[:5].copy_(prefix[f"visual_{component}_{layer}"])
            cache[f"past_{component}_{layer}"] = value
    captured = {}
    for layer, block in enumerate(reference.git.encoder.layer):
        def capture(module, args, index=layer):
            captured[index] = (module.key(args[0])[0], module.value(args[0])[0])
        block.attention.self.register_forward_pre_hook(capture)
    sequence = [1, 5, 7, 9, 11, 13, 17, 19]
    for position, token in enumerate(sequence):
        actual = run("decoder", {**cache, "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
                                  "position": torch.tensor([position], dtype=torch.int32, device="cuda")})
        with torch.inference_mode():
            expected = reference(input_ids=torch.tensor([sequence[:position + 1]], device="cuda"),
                pixel_values=pixels, use_cache=False).logits[:, -1]
        torch.testing.assert_close(actual["logits"], expected, atol=5e-5, rtol=5e-5)
        for layer in range(2):
            for component, wanted in zip(("k", "v"), captured[layer]):
                torch.testing.assert_close(actual[f"present_{component}_{layer}"][:6 + position], wanted,
                                           atol=5e-5, rtol=5e-5)
        cache = {name.replace("present_", "past_"): value for name, value in actual.items() if name.startswith("present_")}
