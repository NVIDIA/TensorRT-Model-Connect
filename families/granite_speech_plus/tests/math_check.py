# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conformer, window projector and scaled decoder against unmodified Transformers."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import GraniteSpeechPlusConfig, GraniteSpeechPlusForConditionalGeneration
    from families.granite_speech_plus.model import compile_engine

    torch.set_num_threads(8)
    torch.manual_seed(393)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = GraniteSpeechPlusConfig(
        audio_token_index=61,
        has_lora_adapter=False,
        window_size=3,
        downsample_rate=3,
        tie_word_embeddings=True,
        encoder_config=dict(
            model_type="granite_speech_plus_encoder",
            hidden_dim=32,
            input_dim=8,
            output_dim=12,
            num_layers=4,
            num_heads=4,
            dim_head=8,
            context_size=8,
            max_pos_emb=16,
            feedforward_mult=2,
            conv_expansion_factor=2,
            conv_kernel_size=3,
            cat_hidden_layers=[1],
        ),
        projector_config=dict(
            model_type="blip_2_qformer",
            hidden_size=32,
            encoder_hidden_size=64,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            cross_attention_frequency=1,
            use_qformer_text_input=False,
        ),
        text_config=dict(
            model_type="granite",
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            max_position_embeddings=256,
            embedding_multiplier=12.0,
            residual_multiplier=0.22,
            attention_multiplier=0.125,
            logits_scaling=8.0,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            tie_word_embeddings=True,
            rope_parameters=dict(
                rope_type="yarn",
                rope_theta=10000.0,
                factor=4.0,
                original_max_position_embeddings=64,
            ),
        ),
    )
    c._attn_implementation = "eager"
    c.text_config._attn_implementation = "eager"
    m = GraniteSpeechPlusForConditionalGeneration(c).eval()
    weights = {k: v.detach().numpy().copy() for k, v in m.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def make(mode, frames):
        e = runtime.deserialize_cuda_engine(
            compile_engine(weights, c.to_dict(), mode, frames=frames, capacity=48, debug=True)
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

    captured = {}

    def hook(name):
        def capture(_m, _a, r):
            value = r[0] if isinstance(r, tuple) else r
            captured[name] = value.detach().clone()

        return capture

    m.model.encoder.input_linear.register_forward_hook(hook("input_projection"))
    for i, l in enumerate(m.model.encoder.layers):
        l.register_forward_hook(hook(f"encoder_layer_{i}"))
    for i, l in enumerate(m.model.projector.qformer.encoder.layer):
        l.register_forward_hook(hook(f"projector_layer_{i}"))
    for i, l in enumerate(m.model.language_model.layers):
        l.register_forward_hook(hook(f"text_layer_{i}"))
    pairs = {frames: (make("audio", frames), make("text", frames)) for frames in (16, 17)}
    m.cuda()
    with torch.inference_mode():
        for frames, (ae, te) in pairs.items():
            values = torch.randn(1, frames, 8, device="cuda")
            encoder = m.model.encoder(values).last_hidden_state
            expected = m.get_audio_features(values).pooler_output
            actual = run(ae, dict(input_features=values))
            compare(actual["encoder_features"], encoder, f"encoder-features-{frames}")
            for name in [
                "input_projection",
                *[f"encoder_layer_{i}" for i in range(4)],
                *[f"projector_layer_{i}" for i in range(2)],
            ]:
                value = captured[name]
                if isinstance(value, tuple):
                    value = value[0]
                compare(actual[name], value, f"{name}-{frames}")
            compare(actual["audio_features"], expected, f"audio-features-{frames}")
            for count in (21, 33, 47):
                ids = (torch.arange(count, device="cuda")[None] % 53) + 3
                ids[:, 3:9] = 61
                features = torch.randn(6, 32, device="cuda")
                embeds = m.model.get_merged_audio_embeddings(ids, features)
                output = m.model.language_model(inputs_embeds=embeds, use_cache=False)
                expected = m.lm_head(output.last_hidden_state[:, -1:])
                padded = torch.zeros(1, 48, dtype=torch.int32)
                padded[:, :count] = ids.cpu().int()
                indices = torch.zeros_like(padded)
                indices[:, 3:9] = torch.arange(6, dtype=torch.int32)
                actual = run(
                    te,
                    dict(
                        input_ids=padded,
                        audio_indices=indices,
                        audio_features=features,
                        last_index=torch.tensor([count - 1], dtype=torch.int32),
                    ),
                )
                for i in range(3):
                    compare(
                        actual[f"text_layer_{i}"][:, :count],
                        captured[f"text_layer_{i}"],
                        f"text-{i}-{frames}-{count}",
                    )
                compare(actual["logits"], expected, f"logits-{frames}-{count}")
