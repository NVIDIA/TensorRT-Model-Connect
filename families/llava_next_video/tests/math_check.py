# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frame isolation, pooling, projection and linearly scaled causal decoding."""


def tiny_model():
    """A seeded small LLaVA-NeXT-Video model (eager attention) and its config."""
    import torch
    from transformers import LlavaNextVideoConfig, LlavaNextVideoForConditionalGeneration

    torch.set_num_threads(8)
    torch.manual_seed(389)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = LlavaNextVideoConfig(
        video_token_index=61,
        image_token_index=60,
        vision_feature_layer=-2,
        vision_feature_select_strategy="default",
        spatial_pool_mode="average",
        spatial_pool_stride=2,
        vision_config=dict(
            model_type="clip_vision_model",
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=4,
            image_size=28,
            patch_size=7,
            hidden_act="quick_gelu",
        ),
        text_config=dict(
            model_type="llama",
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            max_position_embeddings=128,
            rope_parameters=dict(rope_type="linear", rope_theta=10000.0, factor=2.5),
        ),
    )
    c._attn_implementation = "eager"
    c.text_config._attn_implementation = "eager"
    c.vision_config._attn_implementation = "eager"
    return c, LlavaNextVideoForConditionalGeneration(c).eval()


def check_stages():
    import torch
    import tensorrt as trt
    from families.llava_next_video.model import compile_engine

    c, m = tiny_model()
    weights = {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def make(mode):
        e = runtime.deserialize_cuda_engine(
            compile_engine(weights, c.to_dict(), mode, capacity=48, debug=True)
        )
        assert e is not None
        return e, e.create_execution_context()

    ve, te = make("vision"), make("text")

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

    captured = {}

    def hook(name):
        def capture(_m, _a, r):
            captured[name] = r

        return capture

    m.model.vision_tower.pre_layrnorm.register_forward_hook(hook("vision_embedding"))
    for i, l in enumerate(m.model.vision_tower.encoder.layers):
        l.register_forward_hook(hook(f"vision_layer_{i}"))
    m.model.vision_resampler.register_forward_hook(hook("pooled"))
    for i, l in enumerate(m.model.language_model.layers):
        l.register_forward_hook(hook(f"text_layer_{i}"))
    m.cuda()
    with torch.inference_mode():
        pixels = torch.randn(1, 2, 3, 28, 28, device="cuda")
        for reverse in (False, True):
            current = pixels.flip(1) if reverse else pixels
            expected = m.get_video_features(current).pooler_output[0]
            actual = run(ve, dict(pixel_values=current[0]))
            for name in ["vision_embedding", "vision_layer_0", "vision_layer_1", "pooled"]:
                compare(actual[name], captured[name], f"{name}-{reverse}")
            compare(actual["video_features"], expected, f"video_features-{reverse}")
        features = torch.randn(8, 32, device="cuda")
        for count in (19, 33, 47):
            ids = (torch.arange(count, device="cuda")[None] % 53) + 3
            ids[:, 2:10] = 61
            ids[:, count - 2] = 61  # Same token ID outside the video prefix is ordinary text.
            embeds = m.model.language_model.embed_tokens(ids)
            embeds[:, 2:10] = features
            output = m.model.language_model(inputs_embeds=embeds, use_cache=False)
            expected = m.lm_head(output.last_hidden_state[:, -1:])
            padded = torch.zeros(1, 48, dtype=torch.int32)
            padded[:, :count] = ids.cpu().int()
            indices = torch.full_like(padded, -1)
            indices[:, 2:10] = torch.arange(8, dtype=torch.int32)
            actual = run(
                te,
                dict(
                    input_ids=padded,
                    video_indices=indices,
                    video_features=features,
                    last_index=torch.tensor([count - 1], dtype=torch.int32),
                ),
            )
            for i in range(3):
                compare(
                    actual[f"text_layer_{i}"][:, :count],
                    captured[f"text_layer_{i}"],
                    f"text-{i}-{count}",
                )
            compare(actual["logits"], expected, f"logits-{count}")
