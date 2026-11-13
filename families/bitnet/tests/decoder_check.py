# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent upstream AutoBitLinear arithmetic, rounding boundaries, and cached logits."""


def _run(engine, context, inputs):
    import tensorrt as trt
    import torch

    outputs = {engine.get_tensor_name(i): torch.empty(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))),
               dtype=torch.float32, device="cuda") for i in range(engine.num_io_tensors)
               if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT}
    for name, tensor in {**inputs, **outputs}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return outputs


def _check_rounding(config):
    import tensorrt as trt
    import torch
    from transformers.integrations.bitnet import ActQuant
    from families.bitnet.model import Graph

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, config, {}, 8)
    source = network.add_input("input", trt.float32, (3, 8))
    output = graph.activation_quant(source)
    output.name = "quantized"
    network.mark_output(output)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(builder.build_serialized_network(network, options))
    context = engine.create_execution_context()
    values = torch.tensor([[127, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127],
                           [0, 0, 0, 0, 0, 0, 0, 0],
                           [1e-8, -1e-8, 1e-6, -1e-6, 0, 2e-6, -2e-6, 0]], device="cuda")
    actual = _run(engine, context, {"input": values})["quantized"]
    torch.testing.assert_close(actual, ActQuant.apply(values), atol=1e-12, rtol=1e-6)


def check_cached_decoder():
    import tensorrt as trt
    import torch
    from transformers import BitNetConfig, BitNetForCausalLM
    from transformers.integrations.bitnet import AutoBitLinear
    from families.bitnet.model import compile_engine

    torch._dynamo.config.disable = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2038)
    config = BitNetConfig(hidden_size=32, intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
        num_hidden_layers=2, max_position_embeddings=16, vocab_size=64, bos_token_id=1, eos_token_id=2,
        pad_token_id=0, hidden_act="relu2", rms_norm_eps=1e-5, attn_implementation="eager", tie_word_embeddings=True)
    model = BitNetForCausalLM(config).eval()
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.Linear) and name != "lm_head":
            quantized = AutoBitLinear(module.in_features, module.out_features, bias=False, dtype=torch.float32,
                                     online_quant=False)
            with torch.no_grad():
                quantized.weight.copy_(torch.randint(-1, 2, module.weight.shape))
                quantized.weight_scale.fill_(0.03125)
            model.set_submodule(name, quantized)
    native_config = config.to_dict()
    native_config["quantization_config"] = {"quant_method": "bitnet", "linear_class": "autobitlinear",
                                          "quantization_mode": "offline"}
    _check_rounding(native_config)
    weights = {name: value.detach().numpy() for name, value in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(compile_engine(native_config, weights, 8))
    assert engine is not None
    context = engine.create_execution_context()
    model.cuda()
    cache = {f"past_{component}_{layer}": torch.zeros(8, 16, device="cuda")
             for layer in range(2) for component in ("k", "v")}
    sequence = [1, 5, 7, 9, 11, 13, 17, 19]
    for position, token in enumerate(sequence):
        outputs = _run(engine, context, {**cache,
            "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
            "position": torch.tensor([position], dtype=torch.int32, device="cuda")})
        with torch.inference_mode():
            expected = model(torch.tensor([sequence[:position + 1]], device="cuda"), use_cache=False).logits[:, -1]
        torch.testing.assert_close(outputs["logits"], expected, atol=5e-5, rtol=5e-5)
        cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                 if name.startswith("present_")}
