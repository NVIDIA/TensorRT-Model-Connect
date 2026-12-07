# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare dynamic DAC stages and exact residual codebooks with upstream forwards."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import DacConfig, DacModel
    from families.dac.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(349)
    config = DacConfig(
        encoder_hidden_size=4,
        hidden_size=16,
        decoder_hidden_size=32,
        downsampling_ratios=[2, 2],
        upsampling_ratios=[2, 2],
        n_codebooks=3,
        codebook_dim=4,
        codebook_size=16,
        hop_length=4,
        sampling_rate=44100,
    )
    model = DacModel(config).eval()
    with torch.no_grad():
        # Keep this unit fixture nondegenerate through the full codec depth.
        for name, value in model.named_parameters():
            if name.endswith("weight"):
                value.normal_(0, 0.15)
            elif name.endswith("bias"):
                value.normal_(0, 0.01)
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def make(mode):
        engine = runtime.deserialize_cuda_engine(
            compile_engine(weights, config.to_dict(), 128, mode, debug=True)
        )
        assert engine is not None
        return engine, engine.create_execution_context()

    def run(pair, inputs):
        engine, context = pair
        tensors = {k: v.contiguous().cuda() for k, v in inputs.items()}
        for name, value in tensors.items():
            assert context.set_input_shape(name, tuple(value.shape))
        outputs = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                dtype = torch.int32 if engine.get_tensor_dtype(name) == trt.int32 else torch.float32
                outputs[name] = torch.empty(
                    tuple(context.get_tensor_shape(name)), device="cuda", dtype=dtype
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

    enc, dec = make("encode"), make("decode")
    model.cuda()
    captured = {}

    def hook(name):
        def capture(_m, _a, value):
            captured[name] = value

        return capture

    for i, block in enumerate(model.encoder.block):
        block.register_forward_hook(hook(f"encoder_{i}"))
    model.encoder.conv2.register_forward_hook(hook("encoder_hidden"))
    for i, quantizer in enumerate(model.quantizer.quantizers):
        quantizer.in_proj.register_forward_hook(hook(f"projected_{i}"))
    with torch.inference_mode():
        for count in (8, 28, 64):
            audio = torch.randn(1, 1, count, device="cuda") * 0.2
            expected = model.encode(audio)
            actual = run(enc, {"input_values": audio[..., None]})
            for name, value in captured.items():
                compare(actual[name], value, f"{name}-{count}")
            assert actual["audio_codes"].dtype == torch.int32
            torch.testing.assert_close(
                actual["audio_codes"], expected.audio_codes.cpu().to(torch.int32), atol=0, rtol=0
            )
        captured.clear()
        for i, block in enumerate(model.decoder.block):
            block.register_forward_hook(hook(f"decoder_{i}"))
        for frames in (2, 7, 16):
            codes = torch.randint(16, (1, 3, frames), device="cuda")
            quantized = model.quantizer.from_codes(codes)[0]
            expected = model.decode(audio_codes=codes).audio_values
            actual = run(dec, {"audio_codes": codes.to(torch.int32)})
            compare(actual["quantized"], quantized, f"quantized-{frames}")
            for name, value in captured.items():
                compare(actual[name], value, f"{name}-{frames}")
            compare(actual["audio_values"], expected, f"waveform-{frames}")
