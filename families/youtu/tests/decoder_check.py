# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every cached step of a small complete decoder with upstream Youtu."""

# Logit tolerance per engine precision; FP32 Transformers is the reference.
TOLERANCE = {"fp32": 5e-5, "fp16": 2e-2}


def check_cached_decoder(precision="fp32"):
    import tensorrt as trt
    import torch
    from transformers import YoutuConfig, YoutuForCausalLM
    from families.youtu.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2026)
    config = YoutuConfig(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=2, max_position_embeddings=8, vocab_size=64, q_lora_rank=24, kv_lora_rank=12,
        qk_nope_head_dim=8, qk_rope_head_dim=8, qk_head_dim=16, v_head_dim=8, rope_interleave=True,
        rms_norm_eps=1e-5, attn_implementation="eager", initializer_range=0.02, embedding_initializer_range=0.04)
    model = YoutuForCausalLM(config).eval()
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    plan = compile_engine(config.to_dict(), weights, 8, precision=precision)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    model.cuda()
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[precision]
    cache = {f"past_{component}_{layer}": torch.zeros(8, 64 if component == "k" else 32, device="cuda", dtype=dtype)
             for layer in range(2) for component in ("k", "v")}
    sequence = [5, 7, 9, 11, 13, 17, 19, 23]
    for position, token in enumerate(sequence):
        inputs = {**cache, "input_ids": torch.tensor([token], device="cuda", dtype=torch.int32),
                  "position": torch.tensor([position], device="cuda", dtype=torch.int32)}
        outputs = {name: torch.empty(tuple(engine.get_tensor_shape(name)),
                   dtype=torch.float32 if name == "logits" else dtype, device="cuda")
                   for name in map(engine.get_tensor_name, range(engine.num_io_tensors))
                   if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        with torch.inference_mode():
            expected = model(torch.tensor([sequence[:position + 1]], device="cuda"), use_cache=False).logits[:, -1]
        tolerance = TOLERANCE[precision]
        torch.testing.assert_close(outputs["logits"], expected, atol=tolerance, rtol=tolerance)
        cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                 if name.startswith("present_")}
