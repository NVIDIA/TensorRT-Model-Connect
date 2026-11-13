# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small complete upstream model boundaries, including image injection and positions."""


def check_stages(tmp_path):
    import torch
    import tensorrt as trt
    from transformers import Kosmos2Config, Kosmos2ForConditionalGeneration
    from transformers.models.kosmos2.configuration_kosmos2 import (
        Kosmos2TextConfig,
        Kosmos2VisionConfig,
    )
    from families.kosmos2.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(435)
    config = Kosmos2Config(
        vision_config=Kosmos2VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            image_size=28,
            patch_size=7,
        ).to_dict(),
        text_config=Kosmos2TextConfig(
            embed_dim=32,
            ffn_dim=64,
            layers=2,
            attention_heads=4,
            vocab_size=128,
            max_position_embeddings=64,
        ).to_dict(),
        latent_query_num=8,
    )
    config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    model = Kosmos2ForConditionalGeneration(config).cuda().eval()
    weights = {
        name: value.detach().cpu().numpy().copy() for name, value in model.state_dict().items()
    }
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def engine(kind):
        plan = compile_engine(weights, config.to_dict(), 32, kind, debug=True)
        result = runtime.deserialize_cuda_engine(plan)
        assert result is not None
        return result, result.create_execution_context()

    def execute(pair, inputs):
        engine, context = pair
        tensors = {name: value.contiguous().cuda() for name, value in inputs.items()}
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(context.get_tensor_shape(name)), device="cuda")
        tensors.update(outputs)
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {name: value.cpu() for name, value in outputs.items()}

    pixels = torch.randn(1, 3, 28, 28, device="cuda")
    with torch.inference_mode():
        vision = model.vision_model(pixels, output_hidden_states=True)
        normalized = torch.nn.functional.normalize(
            model.vision_model.model.post_layernorm(vision.last_hidden_state), dim=-1
        )
        image_embeds = model.image_to_text_projection(normalized)[0]
    actual_vision = execute(engine("vision"), {"pixel_values": pixels})
    refs = {
        "vision_hidden": vision.last_hidden_state,
        "vision_normalized": normalized,
        "image_embeds": image_embeds,
    }
    refs.update({f"vision_{i}": value for i, value in enumerate(vision.hidden_states[1:])})
    for name, expected in refs.items():
        print(
            "kosmos2 vision",
            name,
            float((actual_vision[name] - expected.cpu()).abs().max()),
            flush=True,
        )
        torch.testing.assert_close(actual_vision[name], expected.cpu(), atol=5e-5, rtol=5e-5)
    text_engine = engine("text")
    for count in (14, 25, 31):
        ids = torch.randint(4, 128, (1, count), device="cuda")
        ids[0, 0] = 0
        if count == 25:
            ids[0, -2] = 1
        image_mask = torch.zeros_like(ids, dtype=torch.bool)
        image_mask[:, 2:10] = True
        captured = {}
        handles = []
        for i, layer in enumerate(model.text_model.model.layers):
            handles.append(
                layer.register_forward_hook(
                    lambda module, inputs, output, index=i: captured.update(
                        {f"text_{index}": output[0].detach().cpu()}
                    )
                )
            )
        with torch.inference_mode():
            expected = model(
                input_ids=ids,
                image_embeds=image_embeds,
                image_embeds_position_mask=image_mask,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                output_hidden_states=True,
            )
        for handle in handles:
            handle.remove()
        padded = torch.full((1, 32), 1, dtype=torch.int32)
        padded[:, :count] = ids.cpu()
        mask = padded.ne(1).int()
        positions = torch.cumsum(mask, dim=1) * mask + 1
        actual = execute(
            text_engine,
            {
                "input_ids": padded,
                "position_ids": positions.to(torch.int32),
                "image_embeds": image_embeds,
                "last_position": torch.tensor([count - 1], dtype=torch.int32),
            },
        )
        captured.update(
            text_embedding=expected.hidden_states[0].cpu(),
            text_hidden=expected.hidden_states[-1].cpu(),
        )
        for name, reference in captured.items():
            print(
                "kosmos2 text",
                count,
                name,
                float((actual[name][:, :count] - reference).abs().max()),
                flush=True,
            )
            torch.testing.assert_close(actual[name][:, :count], reference, atol=5e-5, rtol=5e-5)
        torch.testing.assert_close(
            actual["logits"], expected.logits[:, -1].cpu(), atol=5e-5, rtol=5e-5
        )
    del model
    torch.cuda.empty_cache()
