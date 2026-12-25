# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check local/global encoder windows and every cached decoder output upstream."""


# Tolerance of the TensorRT graph against PyTorch FP32 per build precision.
TOLERANCES = {"fp32": 5e-5, "fp16": 2e-2}


def check_led_graph(precision="fp32"):
    import tensorrt as trt
    import torch
    from transformers import LEDConfig, LEDForConditionalGeneration
    from families.led.model import compile_engine

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(2031)
    config = LEDConfig(d_model=32, encoder_attention_heads=4, decoder_attention_heads=4,
        encoder_layers=2, decoder_layers=2, encoder_ffn_dim=48, decoder_ffn_dim=48,
        max_encoder_position_embeddings=16, max_decoder_position_embeddings=16,
        attention_window=8, vocab_size=64)
    reference = LEDForConditionalGeneration(config).eval()
    weights = {name: tensor.numpy() for name, tensor in reference.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {name: runtime.deserialize_cuda_engine(compile_engine(config.to_dict(), weights, 16, decoder=name == "decoder",
                                                                    precision=precision))
               for name in ("encoder", "decoder")}
    tolerance = TOLERANCES[precision]
    contexts = {name: engine.create_execution_context() for name, engine in engines.items()}
    reference.cuda()

    def run(component, inputs):
        engine, context = engines[component], contexts[component]
        outputs = {engine.get_tensor_name(i): torch.empty(tuple(engine.get_tensor_shape(engine.get_tensor_name(i))),
                   dtype=torch.float32, device="cuda") for i in range(engine.num_io_tensors)
                   if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT}
        for name, tensor in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    for sequence in ([0, 5, 7, 9, 11, 13, 17, 19, 23, 2], [0, 29, 31, 2]):
        ids = torch.tensor(sequence + [1] * (16 - len(sequence)), dtype=torch.int32, device="cuda")
        valid = torch.tensor([1] * len(sequence) + [0] * (16 - len(sequence)), device="cuda", dtype=torch.long)
        additive = (1 - valid).float() * -1e9
        global_mask = torch.zeros(1, 16, dtype=torch.long, device="cuda")
        global_mask[0, 0] = 1
        encoded = run("encoder", {"input_ids": ids, "attention_mask": additive})["encoder_output"]
        with torch.inference_mode():
            expected = reference.led.encoder(input_ids=ids.long()[None], attention_mask=valid[None],
                                             global_attention_mask=global_mask).last_hidden_state[0]
        torch.testing.assert_close(encoded, expected, atol=tolerance, rtol=tolerance)
        cache = {f"past_{component}_{layer}": torch.zeros(16, 32, device="cuda")
                 for layer in range(2) for component in ("k", "v")}
        tokens = [2, 5, 7, 9, 11, 13, 17, 19]
        for position, token in enumerate(tokens):
            outputs = run("decoder", {**cache, "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
                "position": torch.tensor([position], dtype=torch.int32, device="cuda"),
                "encoder_output": encoded, "attention_mask": additive})
            with torch.inference_mode():
                expected = reference(input_ids=ids.long()[None], attention_mask=valid[None],
                    global_attention_mask=global_mask, decoder_input_ids=torch.tensor([tokens[:position + 1]], device="cuda"),
                    use_cache=False).logits[:, -1]
            torch.testing.assert_close(outputs["logits"], expected, atol=tolerance, rtol=tolerance)
            cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                     if name.startswith("present_")}
