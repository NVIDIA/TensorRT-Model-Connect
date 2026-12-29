# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Audio, frame vision, video, multimodal fusion and text stage comparisons."""


def tiny_config():
    from transformers import PeAudioVideoConfig

    text = dict(
        model_type="modernbert",
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        vocab_size=64,
        max_position_embeddings=128,
        local_attention=8,
        global_attn_every_n_layers=3,
        cls_token_id=1,
        bos_token_id=1,
        eos_token_id=2,
        sep_token_id=2,
        pad_token_id=0,
    )
    audio = dict(
        model_type="pe_audio_encoder",
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        dac_config=dict(
            model_type="dac",
            encoder_hidden_size=4,
            hidden_size=16,
            decoder_hidden_size=32,
            downsampling_ratios=[2, 2, 2, 2],
            upsampling_ratios=[2, 2, 2, 2],
            n_codebooks=2,
            codebook_dim=4,
            codebook_size=16,
            sampling_rate=48000,
        ),
    )
    vision = dict(
        model_type="timm_wrapper",
        architecture="vit_pe_core_large_patch14_336",
        num_classes=32,
        model_args=dict(
            img_size=28,
            patch_size=7,
            embed_dim=32,
            depth=2,
            num_heads=4,
            attn_pool_num_heads=4,
            ref_feat_shape=(4, 4),
            mlp_ratio=2,
            attn_pool_mlp_ratio=2,
        ),
    )
    video = dict(
        model_type="pe_video_encoder",
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vision_config=vision,
    )
    c = PeAudioVideoConfig(
        text_config=text,
        audio_video_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            audio_config=audio,
            video_config=video,
        ),
    )
    for config in (
        c,
        c.text_config,
        c.audio_config,
        c.video_config,
        c.audio_video_config,
        c.audio_video_config.audio_config,
        c.audio_video_config.video_config,
    ):
        config._attn_implementation = "eager"
    c.text_config._attn_implementation = "sdpa"
    return c


def tiny_model():
    """The tiny model config, its fp32 PyTorch model on the CPU and its weights."""
    import torch
    from transformers import PeAudioVideoModel

    torch.set_num_threads(8)
    torch.manual_seed(365)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = tiny_config()
    model = PeAudioVideoModel(c).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    return c, model, weights


def check_stages():
    import torch
    import tensorrt as trt
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from families.pe_audio_video.model import compile_engine

    c, model, weights = tiny_model()
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def make(mode):
        e = runtime.deserialize_cuda_engine(
            compile_engine(
                weights, c.to_dict(), mode, samples=320, frames=2, capacity=16, debug=True
            )
        )
        assert e is not None
        return e, e.create_execution_context()

    engines = {mode: make(mode) for mode in ("audio", "vision", "video", "fusion", "text")}

    def run(pair, inputs):
        e, ctx = pair
        values = {k: v.cuda().contiguous() for k, v in inputs.items()}
        outputs = {
            e.get_tensor_name(i): torch.empty(
                tuple(e.get_tensor_shape(e.get_tensor_name(i))), device="cuda"
            )
            for i in range(e.num_io_tensors)
            if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        values.update(outputs)
        for k, v in values.items():
            assert ctx.set_tensor_address(k, v.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def compare(a, b, name):
        print(name, float((a - b.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)

    captured = {}

    def hook(name):
        def capture(_m, _a, r):
            captured[name] = r.detach().clone()

        return capture

    vision = model.video_model.video_encoder.embedder.vision_model.timm_model
    vision.norm_pre.register_forward_hook(hook("vision_embedding"))
    vision.attn_pool.register_forward_hook(hook("vision_pool"))
    for i, layer in enumerate(vision.blocks):
        layer.register_forward_hook(hook(f"vision_layer_{i}"))
    for name, encoder in [
        ("audio", model.audio_model.audio_encoder),
        ("video_model.video_encoder", model.video_model.video_encoder),
        ("audio_video_encoder", model.audio_video_encoder),
        ("text", model.text_model),
    ]:
        for i, layer in enumerate(encoder.layers):
            layer.register_forward_hook(hook(f"{name}_layer_{i}"))
    model = model.cuda()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for reverse in (False, True):
            pixels = torch.randn(2, 3, 28, 28, device="cuda")
            if reverse:
                pixels = pixels.flip(0)
            audio = torch.randn(1, 1, 320, device="cuda") * 0.2
            output = model.audio_model.audio_encoder(audio)
            actual = run(engines["audio"], dict(input_values=audio.reshape(1, 1, 320, 1)))
            for i in range(2):
                compare(actual[f"layer_{i}"], captured[f"audio_layer_{i}"], f"audio-{i}-{reverse}")
            compare(actual["audio_hidden"], output.last_hidden_state, f"audio-output-{reverse}")
            expected_audio = output.last_hidden_state
            logits = model.video_model.video_encoder.embedder.vision_model(pixels).logits
            actual = run(engines["vision"], dict(pixel_values=pixels))
            compare(
                actual["vision_embedding"],
                captured["vision_embedding"],
                f"vision-embedding-{reverse}",
            )
            for i in range(2):
                compare(
                    actual[f"vision_layer_{i}"],
                    captured[f"vision_layer_{i}"],
                    f"vision-{i}-{reverse}",
                )
            compare(
                actual["vision_pool"].reshape(2, 32),
                captured["vision_pool"],
                f"vision-pool-{reverse}",
            )
            compare(actual["vision_logits"], logits, f"vision-logits-{reverse}")
            output = model.video_model.video_encoder(pixel_values_videos=pixels[None])
            actual = run(engines["video"], dict(vision_logits=logits[None]))
            for i in range(2):
                compare(
                    actual[f"video_model.video_encoder_layer_{i}"],
                    captured[f"video_model.video_encoder_layer_{i}"],
                    f"video-{i}-{reverse}",
                )
            compare(actual["video_hidden"], output.last_hidden_state, f"video-output-{reverse}")
            expected_video = output.last_hidden_state
            output = model.audio_video_encoder(input_values=audio, pixel_values_videos=pixels[None])
            actual = run(
                engines["fusion"], dict(audio_hidden=expected_audio, video_hidden=expected_video)
            )
            for i in range(2):
                compare(
                    actual[f"audio_video_encoder_layer_{i}"],
                    captured[f"audio_video_encoder_layer_{i}"],
                    f"fusion-{i}-{reverse}",
                )
            compare(
                actual["embedding"],
                model.audio_video_head(output.pooler_output),
                f"fusion-output-{reverse}",
            )
        for length in (7, 16):
            ids = torch.randint(3, 64, (1, 16), device="cuda")
            mask = torch.zeros(1, 16, device="cuda")
            mask[:, :length] = 1
            expected = model.get_text_audio_video_embeds(ids, mask)
            actual = run(engines["text"], dict(input_ids=ids.int(), attention_mask=mask))
            for i in range(3):
                compare(
                    actual[f"text_layer_{i}"], captured[f"text_layer_{i}"], f"text-{i}-{length}"
                )
            compare(actual["embedding"], expected, f"text-output-{length}")
