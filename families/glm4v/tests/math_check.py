# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent GLM-4V forwards, including bicubic positions and mixed partial RoPE."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import Glm4vConfig, Glm4vForConditionalGeneration
    from families.glm4v.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(325)
    config = Glm4vConfig(
        image_start_token_id=60,
        image_end_token_id=62,
        image_token_id=61,
        video_start_token_id=63,
        video_end_token_id=64,
        video_token_id=65,
        text_config=dict(
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=96,
            max_position_embeddings=128,
            eos_token_id=2,
            pad_token_id=0,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000.0,
                partial_rotary_factor=0.5,
                mrope_section=[1, 1, 2],
            ),
        ),
        vision_config=dict(
            hidden_size=32,
            out_hidden_size=64,
            intermediate_size=96,
            depth=2,
            num_heads=4,
            patch_size=14,
            temporal_patch_size=2,
            spatial_merge_size=2,
            image_size=84,
            attention_bias=False,
        ),
        attn_implementation="eager",
    )
    model = Glm4vForConditionalGeneration(config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def make(mode):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(weights, config.to_dict(), 32, 56, mode, debug=True)
        )
        assert engine is not None
        return engine, engine.create_execution_context()

    def run(pair, inputs):
        engine, context = pair
        tensors = {k: v.cuda().contiguous() for k, v in inputs.items()}
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(engine.get_tensor_shape(name)), device="cuda")
        tensors.update(outputs)
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def compare(a, b, name):
        print(name, float((a - b.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)

    ve, te = make("vision"), make("text")
    model.cuda()
    captured = {}

    def hook(name):
        def capture(_m, _a, result):
            captured[name] = result

        return capture

    visual = model.model.visual
    visual.embeddings.register_forward_hook(hook("vision_embedding"))
    for i, block in enumerate(visual.blocks):
        block.register_forward_hook(hook(f"vision_layer_{i}"))
    visual.downsample.register_forward_hook(hook("downsampled"))
    with torch.inference_mode():
        pixels = torch.randn(16, 1176, device="cuda")
        grid = torch.tensor([[1, 4, 4]], device="cuda")
        expected = visual(pixels, grid_thw=grid).pooler_output
        actual = run(ve, {"pixel_values": pixels})
        for name, value in captured.items():
            if name == "downsampled":
                value = value.reshape(1, 4, 64)
            else:
                value = value[None]
            compare(actual[name], value, name)
        compare(actual["image_features"], expected[None], "image_features")
        features = torch.randn(1, 4, 64, device="cuda")
        for count, start in ((11, 1), (19, 5), (31, 1)):
            ids = torch.arange(count, device="cuda")[None] + 3
            ids[:, start - 1] = 60
            ids[:, start : start + 4] = 61
            ids[:, start + 4] = 62
            types = torch.zeros_like(ids)
            types[:, start : start + 4] = 1
            positions, _ = model.model.get_rope_index(ids, types, image_grid_thw=grid)
            embeds = model.model.language_model.embed_tokens(ids)
            embeds[:, start : start + 4] = features
            reference = model.model.language_model(
                inputs_embeds=embeds,
                position_ids=positions,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                output_hidden_states=True,
            )
            expected = model.lm_head(reference.last_hidden_state[:, -1:])
            padded = torch.zeros(1, 32, dtype=torch.int32)
            padded[:, :count] = ids.cpu().to(torch.int32)
            padded_positions = torch.zeros(3, 32, dtype=torch.int32)
            padded_positions[:, :count] = positions[:, 0].cpu().to(torch.int32)
            indices = torch.zeros(1, 32, dtype=torch.int32)
            indices[:, start : start + 4] = torch.arange(4, dtype=torch.int32)
            actual = run(
                te,
                {
                    "input_ids": padded,
                    "image_indices": indices,
                    "position_ids": padded_positions,
                    "image_features": features,
                    "last_index": torch.tensor([count - 1], dtype=torch.int32),
                },
            )
            compare(actual["text_embedding"][:, :count], embeds, f"text_embedding-{count}")
            compare(
                actual["text_layer_0"][:, :count],
                reference.hidden_states[1],
                f"text_layer-0-{count}",
            )
            compare(actual["logits"], expected, f"logits-{count}")
