# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw encoder, multichannel decoder and DAC boundaries against upstream FP32."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import DiaConfig, DiaForConditionalGeneration, DacConfig, DacModel
    from families.dia.model import compile_engine, compile_codec

    torch.set_num_threads(8)
    torch.manual_seed(361)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    c = DiaConfig(
        encoder_config=dict(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            vocab_size=64,
            max_position_embeddings=128,
        ),
        decoder_config=dict(
            hidden_size=48,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=6,
            num_key_value_heads=2,
            head_dim=8,
            cross_hidden_size=32,
            cross_num_attention_heads=4,
            cross_num_key_value_heads=2,
            cross_head_dim=8,
            vocab_size=40,
            num_channels=3,
            max_position_embeddings=128,
            bos_token_id=38,
            eos_token_id=36,
            pad_token_id=37,
        ),
        delay_pattern=[0, 2, 3],
    )
    c._attn_implementation = "eager"
    c.encoder_config._attn_implementation = "eager"
    c.decoder_config._attn_implementation = "eager"
    model = DiaForConditionalGeneration(c).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def engine(plan):
        e = runtime.deserialize_cuda_engine(plan)
        assert e is not None
        return e, e.create_execution_context()

    def run(pair, source):
        e, ctx = pair
        values = {k: v.cuda().contiguous() for k, v in source.items()}
        for k, v in values.items():
            assert ctx.set_input_shape(k, tuple(v.shape))
        outputs = {
            e.get_tensor_name(i): torch.empty(
                tuple(ctx.get_tensor_shape(e.get_tensor_name(i))), device="cuda"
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

    def compare(actual, expected, name):
        print(name, float((actual - expected.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(actual, expected.cpu(), atol=5e-5, rtol=5e-5)

    captured = {}

    def hook(name):
        def capture(_module, _args, result):
            captured[name] = result.detach().clone()

        return capture

    for i, layer in enumerate(model.model.encoder.layers):
        layer.register_forward_hook(hook(f"encoder_layer_{i}"))
    for i, layer in enumerate(model.model.decoder.layers):
        layer.register_forward_hook(hook(f"decoder_layer_{i}"))
    enc = engine(
        compile_engine(
            weights, c.to_dict(), "encoder", text_capacity=16, audio_capacity=24, debug=True
        )
    )
    dec = engine(
        compile_engine(
            weights, c.to_dict(), "decoder", text_capacity=16, audio_capacity=24, debug=True
        )
    )
    model = model.cuda()
    with torch.inference_mode():
        for text_length in (7, 13, 16):
            ids = torch.randint(3, 64, (1, 16), device="cuda")
            mask = torch.zeros(1, 16, dtype=torch.long, device="cuda")
            mask[:, :text_length] = 1
            additive = (1 - mask.float()).reshape(1, 1, 1, 16) * -1e30
            expected_enc = model.model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            actual = run(enc, dict(input_ids=ids.int(), text_mask=additive))
            for i in range(3):
                compare(
                    actual[f"encoder_layer_{i}"],
                    captured[f"encoder_layer_{i}"],
                    f"encoder-{i}-{text_length}",
                )
            compare(actual["encoder_hidden"], expected_enc, f"encoder-norm-{text_length}")
            for length in (1, 7, 23):
                audio = torch.randint(0, 40, (1, length, 3), device="cuda")
                output = model(
                    encoder_outputs=(expected_enc,),
                    attention_mask=mask,
                    decoder_input_ids=audio,
                    use_cache=False,
                )
                padded = torch.zeros(1, 24, 3, dtype=torch.int32, device="cuda")
                padded[:, :length] = audio.int()
                actual = run(
                    dec,
                    dict(
                        audio_ids=padded,
                        encoder_hidden=expected_enc,
                        text_mask=additive,
                        last_index=torch.tensor([length - 1], dtype=torch.int32),
                    ),
                )
                for i in range(3):
                    compare(
                        actual[f"decoder_layer_{i}"][:, :length],
                        captured[f"decoder_layer_{i}"],
                        f"decoder-{i}-{text_length}-{length}",
                    )
                compare(
                    actual["logits"],
                    output.logits[:, -1].reshape(1, 3, 40),
                    f"logits-{text_length}-{length}",
                )
    codec_config = DacConfig(
        encoder_hidden_size=8,
        decoder_hidden_size=32,
        hidden_size=16,
        n_codebooks=9,
        codebook_dim=8,
        codebook_size=32,
    )
    codec = DacModel(codec_config).eval()
    weights = {k: v.detach().numpy().copy() for k, v in codec.state_dict().items()}
    codec_engine = engine(compile_codec(weights, codec_config.to_dict(), debug=True))
    codec = codec.cuda()
    with torch.inference_mode():
        for length in (1, 7, 32):
            codes = torch.randint(0, 32, (1, 9, length), device="cuda")
            expected = codec.decode(audio_codes=codes).audio_values.reshape(1, -1)
            actual = run(codec_engine, dict(audio_codes=codes.int()))
            compare(actual["audio_values"], expected, f"codec-{length}")
