# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Nondegenerate upstream DAC, group norm, rotary encoder and feature-head checks."""


def tiny_model():
    """A tiny random PE-Audio frame model on the GPU, its config and its audio weights."""
    import torch
    from transformers import PeAudioConfig, PeAudioFrameLevelModel

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(345)
    config = PeAudioConfig(
        audio_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rope_parameters={"rope_type": "default", "rope_theta": 20000},
            dac_config=dict(
                downsampling_ratios=[2, 2],
                encoder_hidden_size=4,
                hidden_size=16,
                codebook_dim=8,
                sampling_rate=48000,
            ),
        ),
        text_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            vocab_size=127,
            pad_token_id=0,
            cls_token_id=1,
            bos_token_id=2,
            eos_token_id=3,
            sep_token_id=4,
            layer_types=["full_attention"],
            rope_parameters={
                "full_attention": {"rope_type": "default", "rope_theta": 160000},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
            },
            max_position_embeddings=128,
        ),
    )
    config.audio_config._attn_implementation = "eager"
    model = PeAudioFrameLevelModel(config).cuda().eval()
    weights = {
        k: v.detach().cpu().numpy().copy()
        for k, v in model.state_dict().items()
        if k.startswith(("audio_encoder.", "audio_head."))
    }
    return config, model, weights


def check_stages():
    import torch
    import tensorrt as trt
    from families.pe_audio.model import compile_engine

    config, model, weights = tiny_model()
    expected = {}

    def hook(name):
        def capture(_m, _a, value):
            expected[name] = value[0] if isinstance(value, tuple) else value

        return capture

    for i, block in enumerate(model.audio_encoder.embedder.dac_encoder.block):
        block.register_forward_hook(hook(f"dac_{i}"))
    model.audio_encoder.embedder.register_forward_hook(hook("embedded"))
    model.audio_encoder.patch_embedder.register_forward_hook(hook("patches"))
    for i, layer in enumerate(model.audio_encoder.layers):
        layer.register_forward_hook(hook(f"layer_{i}"))

    def encoder(_m, _a, value):
        expected["encoder_features"] = value.last_hidden_state

    model.audio_encoder.register_forward_hook(encoder)
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(
        compile_engine(config.to_dict(), weights, samples=160, debug=True)
    )
    assert engine is not None
    context = engine.create_execution_context()
    for seed in (31, 33):
        torch.manual_seed(seed)
        audio = torch.randn(1, 1, 160, device="cuda") * 0.15
        mask = torch.ones(1, 160, device="cuda", dtype=torch.int64)
        with torch.inference_mode():
            expected["features"] = model.get_audio_embeds(audio, padding_mask=mask)
        source = audio[..., None].contiguous()
        assert context.set_tensor_address("input_values", source.data_ptr())
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(
                    tuple(engine.get_tensor_shape(name)), device="cuda", dtype=torch.float32
                )
                assert context.set_tensor_address(name, outputs[name].data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert outputs.keys() == expected.keys()
        for name, value in outputs.items():
            if name.startswith("dac_"):
                value = value.squeeze(-1)
            print(name, seed, float((value - expected[name]).abs().max()), flush=True)
            torch.testing.assert_close(value, expected[name], atol=5e-5, rtol=5e-5)
