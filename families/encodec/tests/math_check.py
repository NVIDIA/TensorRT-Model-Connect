# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare causal reflection, recurrent state, exact codebooks and decoder stages."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import EncodecConfig, EncodecModel
    from families.encodec.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(367)
    config = EncodecConfig(
        hidden_size=8,
        codebook_dim=8,
        codebook_size=16,
        num_filters=4,
        num_lstm_layers=2,
        upsampling_ratios=[2, 2],
        kernel_size=3,
        last_kernel_size=3,
        residual_kernel_size=3,
        target_bandwidths=[48.0],
        sampling_rate=24000,
        normalize=False,
        chunk_length_s=None,
        use_causal_conv=True,
        norm_type="weight_norm",
    )
    model = EncodecModel(config).eval()
    with torch.no_grad():
        for layer in model.quantizer.layers:
            layer.codebook.embed.normal_(0, 0.15)
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def make(mode):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(weights, config.to_dict(), 80, 2, mode, debug=True)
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
                dtype = torch.int32 if engine.get_tensor_dtype(name) == trt.int32 else torch.float32
                outputs[name] = torch.empty(
                    tuple(engine.get_tensor_shape(name)), device="cuda", dtype=dtype
                )
        tensors.update(outputs)
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def compare(a, b, name):
        print(name, float((a - b.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(a, b.cpu(), atol=5e-5, rtol=5e-5)

    encoder, decoder = make("encode"), make("decode")
    model.cuda()
    captured = {}

    def hook(name):
        def capture(_m, _a, value):
            captured[name] = value

        return capture

    for i, layer in enumerate(model.encoder.layers):
        layer.register_forward_hook(hook(f"encoder_{i}"))
    with torch.inference_mode():
        audio = torch.randn(1, 1, 80, device="cuda") * 0.2
        expected = model.encode(audio, bandwidth=48.0)
        actual = run(encoder, {"input_values": audio[..., None]})
        for name, value in captured.items():
            compare(actual[name], value, name)
        torch.testing.assert_close(
            actual["audio_codes"], expected.audio_codes[0].cpu().to(torch.int32), atol=0, rtol=0
        )
        captured.clear()
        for i, layer in enumerate(model.decoder.layers):
            layer.register_forward_hook(hook(f"decoder_{i}"))
        for seed in (42, 43):
            codes = torch.randint(
                16, (1, 2, 20), generator=torch.Generator().manual_seed(seed)
            ).cuda()
            quantized = model.quantizer.decode(codes.transpose(0, 1))
            expected = model.decode(codes[None], audio_scales=[None]).audio_values[:, 0]
            actual = run(decoder, {"audio_codes": codes.to(torch.int32)})
            compare(actual["quantized"], quantized, f"quantized-{seed}")
            for name, value in captured.items():
                compare(actual[name], value, f"{name}-{seed}")
            compare(actual["audio_values"], expected, f"waveform-{seed}")
