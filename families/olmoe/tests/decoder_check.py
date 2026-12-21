# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every cached step of a small complete decoder with upstream OLMoE."""


def check_cached_decoder():
    import tensorrt as trt
    import torch
    from transformers import OlmoeConfig, OlmoeForCausalLM
    from families.olmoe.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2026)
    config = OlmoeConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=2, max_position_embeddings=8, vocab_size=64, intermediate_size=24,
        num_experts=8, num_experts_per_tok=2, norm_topk_prob=False, attn_implementation="eager")
    model = OlmoeForCausalLM(config).eval()
    weights = {}
    for name, tensor in model.state_dict().items():
        if name.endswith(".experts.gate_up_proj"):
            weights[name.replace(".experts.gate_up_proj", ".gate_up")] = tensor.numpy().transpose(0, 2, 1).copy()
        elif name.endswith(".experts.down_proj"):
            weights[name.replace(".experts.down_proj", ".down")] = tensor.numpy().transpose(0, 2, 1).copy()
        else:
            weights[name] = tensor.numpy()
    plan = compile_engine(config.to_dict(), weights, 8)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    model.cuda()
    cache = {f"past_{component}_{layer}": torch.zeros(8, 32, device="cuda")
             for layer in range(2) for component in ("k", "v")}
    sequence = [5, 7, 9, 11, 13, 17, 19, 23]
    for position, token in enumerate(sequence):
        inputs = {**cache, "input_ids": torch.tensor([token], device="cuda", dtype=torch.int32),
                  "position": torch.tensor([position], device="cuda", dtype=torch.int32)}
        outputs = {engine.get_tensor_name(i): torch.empty(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))),
                   dtype=torch.float32, device="cuda") for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            expected = model(torch.tensor([sequence[:position + 1]], device="cuda"), use_cache=False).logits[:, -1]
        torch.testing.assert_close(outputs["logits"], expected, atol=5e-5, rtol=5e-5)
        cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                 if name.startswith("present_")}
