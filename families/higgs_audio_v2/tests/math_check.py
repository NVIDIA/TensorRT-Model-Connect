# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dual text/audio routing, scaled rotary embeddings and acoustic decoder checks."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import (
        HiggsAudioV2Config,
        HiggsAudioV2ForConditionalGeneration,
        HiggsAudioV2TokenizerConfig,
        HiggsAudioV2TokenizerModel,
    )
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from families.higgs_audio_v2.model import compile_engine, compile_codec

    torch.set_num_threads(8)
    torch.manual_seed(421)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = HiggsAudioV2Config(
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=97,
        num_codebooks=3,
        codebook_size=10,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        audio_token_id=3,
        audio_delay_token_id=4,
        audio_bos_token_id=5,
        audio_stream_bos_id=8,
        audio_stream_eos_id=9,
        max_position_embeddings=128,
        rope_parameters=dict(
            rope_type="llama3",
            rope_theta=500000.0,
            factor=32.0,
            original_max_position_embeddings=128,
            low_freq_factor=0.125,
            high_freq_factor=0.5,
        ),
    )
    model = HiggsAudioV2ForConditionalGeneration(c).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def load(plan):
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        return engine, engine.create_execution_context()

    pair = load(compile_engine(weights, c.to_dict(), capacity=16, debug=True))

    def run(pair, inputs):
        e, ctx = pair
        values = {k: v.cuda().contiguous() for k, v in inputs.items()}
        for name, value in values.items():
            if -1 in tuple(e.get_tensor_shape(name)):
                assert ctx.set_input_shape(name, tuple(value.shape))
        outputs = {
            e.get_tensor_name(i): torch.empty(
                tuple(ctx.get_tensor_shape(e.get_tensor_name(i))), device="cuda"
            )
            for i in range(e.num_io_tensors)
            if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        for name, value in {**values, **outputs}.items():
            assert ctx.set_tensor_address(name, value.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    model = model.cuda().eval()
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for positions in ([2, 4, 5, 9], list(range(8, 16))):
            ids = torch.randint(6, 97, (1, 16), device="cuda")
            ids[:, positions] = 3
            ids[:, positions[-1]] = 4
            audio = torch.randint(0, 10, (1, len(positions), 3), device="cuda")
            full_audio = torch.zeros(1, 16, 3, device="cuda", dtype=torch.int32)
            full_audio[:, positions] = audio.to(torch.int32)
            layers = []
            handles = [
                layer.register_forward_hook(lambda m, a, o: layers.append(o.detach().cpu()))
                for layer in model.model.layers
            ]
            ref = model(
                input_ids=ids,
                audio_input_ids=audio,
                audio_input_ids_mask=torch.ones(1, len(positions), device="cuda", dtype=torch.bool),
                use_cache=False,
                output_hidden_states=True,
            )
            actual = run(
                pair,
                dict(
                    input_ids=ids.to(torch.int32),
                    audio_ids=full_audio,
                    last_index=torch.tensor([15], device="cuda", dtype=torch.int32),
                ),
            )
            for i, value in enumerate(layers):
                torch.testing.assert_close(
                    actual[f"decoder_layer_{i}"], value, atol=5e-5, rtol=5e-5
                )
            torch.testing.assert_close(
                actual["decoder_hidden"], ref.hidden_states[-1].cpu(), atol=5e-5, rtol=5e-5
            )
            expected = ref.logits[:, -1].reshape(1, 3, 10).cpu()
            torch.testing.assert_close(actual["logits"], expected, atol=5e-5, rtol=5e-5)
            print("dual-ffn", positions, float((actual["logits"] - expected).abs().max()))
            for handle in handles:
                handle.remove()
    cc = HiggsAudioV2TokenizerConfig(
        sample_rate=240,
        target_bandwidths=[0.32],
        codebook_size=16,
        codebook_dim=4,
        acoustic_model_config=dict(
            model_type="dac",
            encoder_hidden_size=4,
            decoder_hidden_size=32,
            hidden_size=16,
            downsampling_ratios=[3, 2],
            upsampling_ratios=[3, 2],
            n_codebooks=2,
            codebook_dim=4,
            codebook_size=16,
        ),
        semantic_model_config=dict(
            model_type="hubert",
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            conv_dim=[4] * 7,
            num_conv_pos_embeddings=8,
            num_conv_pos_embedding_groups=2,
        ),
    )
    codec = HiggsAudioV2TokenizerModel(cc).eval()
    for quantizer in codec.quantizer.quantizers:
        quantizer.codebook.embed.normal_(mean=0, std=0.5)
    weights = {k: v.detach().numpy().copy() for k, v in codec.state_dict().items()}
    shape = dict(
        num_codebooks=cc.num_quantizers,
        codebook_dim=cc.codebook_dim,
        hidden_size=cc.acoustic_model_config.hidden_size,
        upsampling_ratios=cc.acoustic_model_config.upsampling_ratios,
    )
    pair = load(compile_codec(weights, shape, debug=True))
    codec = codec.cuda().eval()
    with torch.inference_mode():
        for length in (1, 7, 32):
            codes = torch.randint(0, 16, (1, cc.num_quantizers, length), device="cuda")
            expected = {}

            def hook(name):
                def capture(m, a, o):
                    expected[name] = o.detach().cpu()

                return capture

            handles = [codec.quantizer.register_forward_hook(hook("quantized"))]
            for i, block in enumerate(codec.acoustic_decoder.block):
                handles.append(block.register_forward_hook(hook(f"decoder_{i}")))
            reference = codec.decode(codes).audio_values.cpu().reshape(1, -1)
            # quantizer.decode is a method rather than __call__; retain its raw output directly.
            expected["quantized"] = (
                codec.quantizer.decode(codes.transpose(0, 1)).transpose(1, 2).cpu()
            )
            actual = run(pair, {"audio_codes": codes.to(torch.int32)})
            for name, value in expected.items():
                torch.testing.assert_close(actual[name], value, atol=5e-5, rtol=5e-5)
            torch.testing.assert_close(actual["audio_values"], reference, atol=5e-5, rtol=5e-5)
            assert reference.shape == (1, length * 6)
            print("codec", length, float((actual["audio_values"] - reference).abs().max()))
            for handle in handles:
                handle.remove()
