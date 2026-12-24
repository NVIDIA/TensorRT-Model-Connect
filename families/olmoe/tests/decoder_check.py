# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare every cached step of a small complete decoder with upstream OLMoE."""

SEQUENCE = [5, 7, 9, 11, 13, 17, 19, 23]


def _bf16_bits(array):
    import ml_dtypes
    import numpy as np

    return np.ascontiguousarray(array.astype(ml_dtypes.bfloat16).view(np.uint16))


def tiny_model(precision="fp32"):
    """A random tiny OLMoE, its config and its weights in the ``load_weights`` layout of ``precision``."""
    import torch
    from transformers import OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(2026)
    config = OlmoeConfig(hidden_size=32, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=2, max_position_embeddings=8, vocab_size=64, intermediate_size=24,
        num_experts=8, num_experts_per_tok=2, norm_topk_prob=False, attn_implementation="eager")
    model = OlmoeForCausalLM(config).eval()
    sixteen = precision == "bf16"
    weights = {}
    for name, tensor in model.state_dict().items():
        if name.endswith(".experts.gate_up_proj"):
            name, value = name.replace(".experts.gate_up_proj", ".gate_up"), tensor.numpy().transpose(0, 2, 1).copy()
        elif name.endswith(".experts.down_proj"):
            name, value = name.replace(".experts.down_proj", ".down"), tensor.numpy().transpose(0, 2, 1).copy()
        else:
            value = tensor.numpy()
        sixteen_weight = name.endswith((".gate_up", ".down", "_proj.weight")) or name in (
            "model.embed_tokens.weight", "lm_head.weight")
        weights[name] = _bf16_bits(value) if sixteen and sixteen_weight else value
    return config, model, weights


def engine_logits(plan, sequence=SEQUENCE):
    """Logits of every cached step of ``plan`` fed ``sequence``, driven like the runtime."""
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    cache = {engine.get_tensor_name(i): torch.zeros(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))), device="cuda")
             for i in range(engine.num_io_tensors) if engine.get_tensor_name(i).startswith("past_")}
    rows = []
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
        rows.append(outputs["logits"].clone())
        cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                 if name.startswith("present_")}
    return torch.cat(rows)


def check_cached_decoder(precision="fp32"):
    """Every cached step of a tiny ``precision`` engine against FP32 ``transformers``.

    ``bf16`` stores the weights that ``load_weights`` keeps in bf16 as bf16 bits and allows the
    bf16 rounding of those weights and their GEMM inputs.
    """
    import torch
    from families.olmoe.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config, model, weights = tiny_model(precision)
    actual = engine_logits(compile_engine(config.to_dict(), weights, 8))
    model.cuda()
    with torch.inference_mode():
        expected = torch.cat([model(torch.tensor([SEQUENCE[:position + 1]], device="cuda"), use_cache=False).logits[:, -1]
                              for position in range(len(SEQUENCE))])
    tolerance = 3e-2 if precision == "bf16" else 5e-5
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
