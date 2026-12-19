# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Vision and both retrieval modes against the unmodified published forward."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import ColQwen2Config, ColQwen2ForRetrieval
    from families.colqwen2.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(377)
    c = ColQwen2Config(
        embedding_dim=12,
        vlm_config=dict(
            model_type="qwen2_vl",
            image_token_id=61,
            vision_start_token_id=60,
            vision_end_token_id=62,
            text_config=dict(
                model_type="qwen2_vl_text",
                hidden_size=32,
                intermediate_size=48,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=3,
                vocab_size=64,
                max_position_embeddings=128,
                rope_parameters=dict(
                    rope_type="default", rope_theta=1000000.0, mrope_section=[1, 1, 2]
                ),
            ),
            vision_config=dict(
                model_type="qwen2_vl_vision",
                embed_dim=32,
                hidden_size=32,
                depth=3,
                num_heads=4,
                patch_size=4,
                spatial_merge_size=2,
                temporal_patch_size=2,
                hidden_act="quick_gelu",
            ),
        ),
    )
    c._attn_implementation = "eager"
    c.vlm_config._attn_implementation = "eager"
    c.vlm_config.vision_config._attn_implementation = "eager"
    c.vlm_config.text_config._attn_implementation = "eager"
    upstream = ColQwen2ForRetrieval(c).eval()
    weights = {k: v.detach().numpy().copy() for k, v in upstream.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def make(mode):
        e = runtime.deserialize_cuda_engine(
            compile_engine(weights, c.to_dict(), mode, capacity=48, image_size=32, debug=True)
        )
        assert e is not None
        return e, e.create_execution_context()

    def run(pair, source):
        e, ctx = pair
        v = {k: t.cuda().contiguous() for k, t in source.items()}
        out = {
            e.get_tensor_name(i): torch.empty(
                tuple(e.get_tensor_shape(e.get_tensor_name(i))), device="cuda"
            )
            for i in range(e.num_io_tensors)
            if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        v.update(out)
        for k, t in v.items():
            assert ctx.set_tensor_address(k, t.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: t.cpu() for k, t in out.items()}

    def compare(a, b, name):
        print(name, float((a - b.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)

    ve, te = make("vision"), make("text")
    upstream.cuda()
    captured = {}

    def hook(name):
        def capture(_m, _a, r):
            captured[name] = r

        return capture

    for i, l in enumerate(upstream.vlm.visual.blocks):
        l.register_forward_hook(hook(f"vision_layer_{i}"))
    for i, l in enumerate(upstream.vlm.language_model.layers):
        l.register_forward_hook(hook(f"text_layer_{i}"))
    with torch.inference_mode():
        pixels = torch.randn(64, 96, device="cuda")
        features = upstream.vlm.visual(
            pixels, grid_thw=torch.tensor([[1, 8, 8]], device="cuda")
        ).pooler_output
        actual = run(ve, {"pixel_values": pixels})
        for i in range(3):
            compare(actual[f"vision_layer_{i}"][0], captured[f"vision_layer_{i}"], f"vision-{i}")
        compare(actual["image_features"][0], features, "image_features")
        for image, count in [(True, 33), (False, 21), (True, 47), (False, 47)]:
            ids = (torch.arange(count, device="cuda")[None] % 50) + 3
            if image:
                ids[:, 3:19] = 61
            expected = upstream(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                pixel_values=pixels[None] if image else None,
                image_grid_thw=torch.tensor([[1, 8, 8]], device="cuda") if image else None,
                use_cache=False,
            ).embeddings
            padded = torch.zeros(1, 48, dtype=torch.int32)
            padded[:, :count] = ids.cpu().int()
            mask = torch.zeros(1, 48)
            mask[:, :count] = 1
            indices = torch.zeros(1, 48, dtype=torch.int32)
            if image:
                indices[:, 3:19] = torch.arange(16, dtype=torch.int32)
            actual = run(
                te,
                dict(
                    input_ids=padded,
                    attention_mask=mask,
                    image_indices=indices,
                    image_features=features,
                ),
            )
            for i in range(3):
                compare(
                    actual[f"text_layer_{i}"][:, :count],
                    captured[f"text_layer_{i}"],
                    f"text-{i}-{image}-{count}",
                )
            compare(actual["embeddings"][:, :count], expected, f"embeddings-{image}-{count}")
            assert torch.count_nonzero(actual["embeddings"][:, count:]) == 0
