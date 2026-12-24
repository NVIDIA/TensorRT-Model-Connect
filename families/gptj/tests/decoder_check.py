# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every cached step of a small complete decoder with upstream GPT-J."""

# Largest logit error relative to max(1, largest reference logit), per precision.
TOLERANCE = {"fp32": 5e-5, "fp16": 1e-2, "bf16": 5e-2}


def check_cached_decoder(precision="fp32"):
    """Build the small decoder in ``precision`` and compare every step with the FP32 reference."""
    import tensorrt as trt
    import torch
    from transformers import GPTJConfig, GPTJForCausalLM
    from families.gptj.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2026)
    config = GPTJConfig(n_embd=32, n_head=4, n_layer=2, n_positions=8, rotary_dim=4,
                       vocab_size=64, attn_implementation="eager")
    model = GPTJForCausalLM(config).eval()
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    plan = compile_engine(config.to_dict(), weights, 8, precision=precision)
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
        if precision == "fp32":
            torch.testing.assert_close(outputs["logits"], expected, atol=5e-5, rtol=5e-5)
        else:
            error = float((outputs["logits"] - expected).abs().max()) / max(1.0, float(expected.abs().max()))
            assert error <= TOLERANCE[precision], (precision, position, error)
        cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                 if name.startswith("present_")}
