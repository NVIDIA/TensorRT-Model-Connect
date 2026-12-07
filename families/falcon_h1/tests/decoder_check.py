# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare MuP-scaled parallel branches and every Mamba-2/attention cache value."""


def check_cached_decoder():
    import tensorrt as trt
    import torch
    from transformers import FalconH1Config, FalconH1ForCausalLM
    from transformers.models.falcon_h1.modeling_falcon_h1 import FalconHybridMambaAttentionDynamicCache
    from families.falcon_h1.model import compile_engine, state_specs

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2034)
    config = FalconH1Config(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, vocab_size=64, max_position_embeddings=8,
        mamba_d_ssm=32, mamba_n_heads=4, mamba_d_head=8, mamba_d_state=4, mamba_n_groups=1,
        mamba_d_conv=4, mamba_chunk_size=4, mamba_rms_norm=False, projectors_bias=False,
        embedding_multiplier=0.5, lm_head_multiplier=0.25, attention_in_multiplier=1.2,
        attention_out_multiplier=0.7, key_multiplier=0.8, ssm_in_multiplier=0.75, ssm_out_multiplier=0.5,
        ssm_multipliers=[1.1, 0.9, 1.2, 0.8, 1.3], mlp_multipliers=[0.7, 0.9],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0}, attn_implementation="eager")
    model = FalconH1ForCausalLM(config).eval()
    weights = {name: value.numpy() for name, value in model.state_dict().items()}
    plan = compile_engine(config.to_dict(), weights, 8)
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    model.cuda()
    specs = state_specs(config.to_dict(), 8)
    states = {spec["input"]: torch.zeros(spec["shape"], device="cuda") for spec in specs}
    sequence = [1, 5, 7, 9, 13, 17, 19, 23]
    for position, token in enumerate(sequence):
        inputs = {**states, "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
                  "position": torch.tensor([position], dtype=torch.int32, device="cuda")}
        outputs = {engine.get_tensor_name(i): torch.empty(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))),
                   dtype=torch.float32, device="cuda") for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        reference_cache = FalconHybridMambaAttentionDynamicCache(
            config, batch_size=1, dtype=torch.float32, devices=["cuda"] * config.num_hidden_layers)
        with torch.inference_mode():
            expected = model(torch.tensor([sequence[:position + 1]], device="cuda"),
                past_key_values=reference_cache, use_cache=True).logits[:, -1]
        torch.testing.assert_close(outputs["logits"], expected, atol=5e-5, rtol=5e-5)
        for spec in specs:
            component, layer = spec["input"].removeprefix("past_").rsplit("_", 1)
            layer = int(layer)
            actual = outputs[spec["output"]]
            if component == "conv":
                expected = reference_cache.conv_states[layer][0]
            elif component == "ssm":
                expected = reference_cache.ssm_states[layer][0].reshape(config.mamba_d_ssm, config.mamba_d_state)
            else:
                expected = getattr(reference_cache, "key_cache" if component == "k" else "value_cache")[layer][0]
                expected = expected.permute(1, 0, 2).reshape(position + 1, -1)
                actual = actual[:position + 1]
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        states = {spec["input"]: outputs[spec["output"]] for spec in specs}
