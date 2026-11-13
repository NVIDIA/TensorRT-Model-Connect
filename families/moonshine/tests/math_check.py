# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the actual checkpoint's complete encoder and cached decoder logits."""


def check_math(model_dir):
    import json
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers import MoonshineForConditionalGeneration
    from families.moonshine.model import compile_engine, feature_length, load_weights

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = json.loads((model_dir / "config.json").read_text())
    weights = load_weights(model_dir, config)
    reference = MoonshineForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", trust_remote_code=False,
    ).cuda().eval()
    samples, capacity = 4096, 8
    frames, width = feature_length(samples), config["hidden_size"]
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {name: runtime.deserialize_cuda_engine(compile_engine(config, weights, capacity, name, samples=samples))
               for name in ("encoder", "decoder")}
    contexts = {name: engine.create_execution_context() for name, engine in engines.items()}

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

    audio = torch.from_numpy(np.random.default_rng(2029).normal(0, 0.05, samples).astype(np.float32)).cuda()
    mask = torch.ones(frames, device="cuda")
    encoded = run("encoder", {"input_values": audio.reshape(1, 1, samples, 1), "encoder_mask": mask})["encoder_hidden_states"]
    with torch.inference_mode():
        expected_encoder = reference.model.encoder(input_values=audio[None], attention_mask=torch.ones(1, samples, device="cuda", dtype=torch.long)).last_hidden_state
    torch.testing.assert_close(encoded, expected_encoder[0], atol=5e-4, rtol=0)
    cache = {f"past_{component}_{layer}": torch.zeros(capacity, width, device="cuda")
             for layer in range(config["decoder_num_hidden_layers"]) for component in ("k", "v")}
    sequence = [1, 5, 7, 9, 11, 13, 17, 19]
    for position, token in enumerate(sequence):
        outputs = run("decoder", {**cache, "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
            "position": torch.tensor([position], dtype=torch.int32, device="cuda"),
            "encoder_hidden_states": encoded, "encoder_mask": mask})
        with torch.inference_mode():
            hidden = reference.model.decoder(input_ids=torch.tensor([sequence[:position + 1]], device="cuda"),
                encoder_hidden_states=expected_encoder, encoder_attention_mask=mask[None], use_cache=False).last_hidden_state
            expected = reference.proj_out(hidden[:, -1])
        torch.testing.assert_close(outputs["logits"], expected, atol=5e-4, rtol=0)
        cache = {name.replace("present_", "past_"): tensor for name, tensor in outputs.items()
                 if name.startswith("present_")}
