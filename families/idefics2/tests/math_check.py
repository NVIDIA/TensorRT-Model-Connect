# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unmodified Idefics2 boundaries with nonuniform synthetic image features."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import Idefics2Config, Idefics2ForConditionalGeneration
    from families.idefics2.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(411)
    config = Idefics2Config(
        image_token_id=61,
        vision_config=dict(
            hidden_size=24,
            intermediate_size=40,
            num_attention_heads=4,
            num_hidden_layers=2,
            image_size=56,
            patch_size=14,
        ),
        text_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=2,
            vocab_size=64,
            max_position_embeddings=128,
            sliding_window=128,
        ),
        perceiver_config=dict(
            resampler_n_latents=4,
            resampler_depth=2,
            resampler_n_heads=4,
            num_key_value_heads=2,
            resampler_head_dim=6,
        ),
        attn_implementation="eager",
    )
    upstream = Idefics2ForConditionalGeneration(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in upstream.state_dict().items()}
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def make(mode):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(weights, config.to_dict(), 48, 28, mode, debug=True)
        )
        assert engine is not None
        return engine, engine.create_execution_context()

    def run(pair, source):
        engine, context = pair
        tensors = {k: v.cuda().contiguous() for k, v in source.items()}
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        tensors.update(outputs)
        for k, v in tensors.items():
            assert context.set_tensor_address(k, v.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def compare(a, b, name):
        print(name, float((a - b.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)

    ve, te = make("vision"), make("text")
    upstream.cuda()
    captured = {}

    def hook(name):
        def capture(_m, _args, result):
            captured[name] = result

        return capture

    vision = upstream.model.vision_model
    vision.embeddings.register_forward_hook(hook("vision_embedding"))
    for i, layer in enumerate(vision.encoder.layers):
        layer.register_forward_hook(hook(f"vision_layer_{i}"))
    vision.post_layernorm.register_forward_hook(hook("vision_hidden"))
    connector = upstream.model.connector
    connector.modality_projection.register_forward_hook(hook("projected"))
    for i, layer in enumerate(connector.perceiver_resampler.layers):
        layer.register_forward_hook(hook(f"perceiver_{i}"))
    with torch.inference_mode():
        image = torch.randn(1, 3, 28, 28, device="cuda")
        pixels = image[None]
        expected = upstream.model.get_image_features(pixels).pooler_output.reshape(1, 4, 32)
        actual = run(ve, {"pixel_values": image})
        for name, value in captured.items():
            compare(actual[name], value, name)
        compare(actual["image_features"], expected, "image_features")
        features = torch.randn(20, 32, device="cuda")
        for count in (27, 37, 47):
            ids = (torch.arange(count, device="cuda")[None] % 57) + 3
            ids[:, 2:22] = 61
            indices = torch.zeros(1, 48, dtype=torch.int32)
            indices[:, 2:22] = torch.arange(20, dtype=torch.int32)
            padded = torch.zeros(1, 48, dtype=torch.int32)
            padded[:, :count] = ids.cpu().to(torch.int32)
            embeds = upstream.model.text_model.embed_tokens(ids)
            embeds[:, 2:22] = features
            references = upstream.model.text_model(
                inputs_embeds=embeds, use_cache=False, output_hidden_states=True
            )
            expected = upstream.lm_head(references.last_hidden_state[:, -1:])
            actual = run(
                te,
                {
                    "input_ids": padded,
                    "image_indices": indices,
                    "image_features": features,
                    "last_index": torch.tensor([count - 1], dtype=torch.int32),
                },
            )
            compare(actual["text_embedding"][:, :count], embeds, f"text_embedding-{count}")
            for i in range(config.text_config.num_hidden_layers - 1):
                compare(
                    actual[f"text_layer_{i}"][:, :count],
                    references.hidden_states[i + 1],
                    f"text_layer-{i}-{count}",
                )
            compare(actual["logits"], expected, f"logits-{count}")
