# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check pinned LongRoPE tables, residual scaling, and all cached decoder steps."""


def check_cached_decoder(model_dir):
    import json
    import sys
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import AutoModelForCausalLM
    from families.minicpm3.model import compile_engine, rotary_tables
    from families.minicpm3.tests.reference import reference_config

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2032)
    config = reference_config(model_dir)
    config.update({"hidden_size": 32, "intermediate_size": 48, "num_attention_heads": 4,
        "num_key_value_heads": 4, "num_hidden_layers": 2, "max_position_embeddings": 16,
        "vocab_size": 64, "q_lora_rank": 24, "kv_lora_rank": 12, "qk_nope_head_dim": 8,
        "qk_rope_head_dim": 4, "rms_norm_eps": 1e-5, "initializer_range": 0.02,
        "dim_model_base": 16, "scale_emb": 12, "scale_depth": 1.4, "bos_token_id": 1,
        "eos_token_id": [2, 3], "pad_token_id": 0,
        "rope_scaling": {"type": "longrope", "short_factor": [1.1, 1.2], "long_factor": [1.5, 2.0],
                         "original_max_position_embeddings": 8}})
    config._attn_implementation = "eager"
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, torch_dtype=torch.float32).eval()
    module = sys.modules[model.__class__.__module__]
    pinned = json.loads((model_dir / "config.json").read_text())
    scaling = pinned["rope_scaling"]
    rotary = module.MiniCPMLongRoPE(pinned["qk_rope_head_dim"], pinned["max_position_embeddings"],
        base=pinned.get("rope_theta", 10000.0), short_factor=scaling["short_factor"],
        long_factor=scaling["long_factor"], original_max_position_embeddings=scaling["original_max_position_embeddings"])
    actual = rotary_tables(pinned, 128)
    np.testing.assert_allclose(actual[0], rotary.cos_cached[:128].numpy(), atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual[1], rotary.sin_cached[:128].numpy(), atol=2e-6, rtol=2e-6)
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    plan = compile_engine(config.to_dict(), weights, 8)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    model.cuda()
    cache = {f"past_{component}_{layer}": torch.zeros(8, 48 if component == "k" else 32, device="cuda")
             for layer in range(2) for component in ("k", "v")}
    sequence = [1, 5, 7, 9, 11, 13, 17, 19]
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
