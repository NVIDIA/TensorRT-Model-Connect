# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare logits and every recurrent/attention state with the hybrid reference."""


def check_cached_decoder():
    import tensorrt as trt
    import torch
    from transformers import JambaConfig, JambaForCausalLM
    from transformers.models.jamba.modeling_jamba import HybridMambaAttentionDynamicCache
    from families.jamba.model import compile_engine, state_specs

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2033)
    config = JambaConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=6,
        num_attention_heads=2, num_key_value_heads=1, num_experts=4, num_experts_per_tok=2,
        attn_layer_period=3, attn_layer_offset=2, expert_layer_period=2, expert_layer_offset=1,
        mamba_d_state=4, mamba_dt_rank=4, mamba_expand=2, mamba_d_conv=4, use_mamba_kernels=False,
        vocab_size=32, attn_implementation="eager")
    model = JambaForCausalLM(config).eval()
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
    specs = state_specs(config.to_dict(), 8)
    states = {spec["input"]: torch.zeros(spec["shape"], device="cuda") for spec in specs}
    sequence = [1, 5, 7, 9, 11, 13, 17, 19]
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
        reference_cache = HybridMambaAttentionDynamicCache(config, batch_size=1, dtype=torch.float32, device="cuda")
        with torch.inference_mode():
            expected = model(torch.tensor([sequence[:position + 1]], device="cuda"),
                past_key_values=reference_cache, use_cache=True).logits[:, -1]
        torch.testing.assert_close(outputs["logits"], expected, atol=5e-5, rtol=5e-5)
        for spec in specs:
            component, layer = spec["input"].removeprefix("past_").rsplit("_", 1)
            layer = int(layer)
            actual = outputs[spec["output"]]
            if component in ("conv", "ssm"):
                expected = getattr(reference_cache, component + "_states")[layer][0]
            else:
                expected = getattr(reference_cache, "key_cache" if component == "k" else "value_cache")[layer][0]
                expected = expected.permute(1, 0, 2).reshape(position + 1, -1)
                actual = actual[:position + 1]
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        states = {spec["input"]: outputs[spec["output"]] for spec in specs}
