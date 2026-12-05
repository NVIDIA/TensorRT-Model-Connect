# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""All eight projector routes and deepstack layers against unmodified Transformers."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import Granite4VisionConfig, Granite4VisionForConditionalGeneration
    from families.granite4_vision.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(331)
    config = Granite4VisionConfig(
        image_token_id=61,
        tie_word_embeddings=True,
        downsample_rate="2/4",
        vision_feature_select_strategy="full",
        image_grid_pinpoints=[[32, 32]],
        deepstack_layer_map=[[-4, 3], [-3, 2], [-2, 1], [-1, 0]],
        spatial_target_layers=[4, 5, 6, 7],
        vision_config=dict(
            model_type="siglip_vision_model",
            hidden_size=24,
            intermediate_size=40,
            num_attention_heads=4,
            num_hidden_layers=4,
            image_size=32,
            patch_size=4,
        ),
        text_config=dict(
            model_type="granite4_vision_text",
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_hidden_layers=8,
            vocab_size=64,
            max_position_embeddings=128,
            embedding_multiplier=12.0,
            residual_multiplier=0.22,
            attention_multiplier=0.125,
            logits_scaling=10.0,
        ),
        qformer_config=dict(
            model_type="blip_2_qformer",
            hidden_size=24,
            encoder_hidden_size=24,
            intermediate_size=40,
            num_attention_heads=4,
            num_hidden_layers=1,
            cross_attention_frequency=1,
            use_qformer_text_input=False,
        ),
        attn_implementation="eager",
    )
    config.text_config._attn_implementation = "eager"
    config.vision_config._attn_implementation = "eager"
    upstream = Granite4VisionForConditionalGeneration(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in upstream.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def make(mode):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(weights, config.to_dict(), mode, capacity=64, debug=True)
        )
        assert engine is not None
        return engine, engine.create_execution_context()

    def run(pair, source):
        engine, ctx = pair
        values = {k: v.cuda().contiguous() for k, v in source.items()}
        out = {
            engine.get_tensor_name(i): torch.empty(
                tuple(engine.get_tensor_shape(engine.get_tensor_name(i))), device="cuda"
            )
            for i in range(engine.num_io_tensors)
            if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        values.update(out)
        for k, v in values.items():
            assert ctx.set_tensor_address(k, v.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in out.items()}

    def compare(a, b, name):
        print(name, float((a - b.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)

    ve, te = make("vision"), make("text")
    upstream.cuda()
    captured = {}

    def hook(name):
        def capture(_m, _a, result):
            captured[name] = result

        return capture

    upstream.model.vision_tower.embeddings.register_forward_hook(hook("vision_embedding"))
    for i, l in enumerate(upstream.model.vision_tower.encoder.layers):
        l.register_forward_hook(hook(f"vision_layer_{i}"))
    for i, l in enumerate(upstream.model.language_model.layers):
        l.register_forward_hook(hook(f"text_layer_{i}"))
    with torch.inference_mode():
        pixels = torch.randn(2, 3, 32, 32, device="cuda")
        encoded = upstream.get_image_features(pixels, image_sizes=torch.tensor([[32, 32]]))
        expected_features = {
            f"features_{layer}": values[0][None] for layer, values in encoded.deepstack_features
        }
        actual = run(ve, {"pixel_values": pixels})
        for name, value in captured.items():
            compare(actual[name], value, name)
        for name, value in expected_features.items():
            compare(actual[name], value, name)
        for count in (49, 57, 63):
            ids = (torch.arange(count, device="cuda")[None] % 57) + 3
            ids[:, 2:38] = 61
            indices = torch.zeros(1, 64, dtype=torch.int32)
            indices[:, 2:38] = torch.arange(36, dtype=torch.int32)
            padded = torch.zeros(1, 64, dtype=torch.int32)
            padded[:, :count] = ids.cpu().int()
            expected = upstream(
                input_ids=ids, mm_encoder_outputs={"image": encoded}, use_cache=False
            ).logits[:, -1:]
            source = dict(
                input_ids=padded,
                image_indices=indices,
                last_index=torch.tensor([count - 1], dtype=torch.int32),
            )
            source.update({k: v.reshape(36, 32) for k, v in expected_features.items()})
            actual = run(te, source)
            for i in range(8):
                compare(
                    actual[f"text_layer_{i}"][:, :count],
                    captured[f"text_layer_{i}"],
                    f"layer-{i}-{count}",
                )
            compare(actual["logits"], expected, f"logits-{count}")
