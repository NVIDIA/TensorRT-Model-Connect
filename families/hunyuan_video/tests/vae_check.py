# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw five-frame causal VAE comparison, including replicate padding and upsampling."""


def check_vae():
    import torch
    import tensorrt as trt
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from diffusers import AutoencoderKLHunyuanVideo
    from families.hunyuan_video.model import compile_engine

    torch.set_num_threads(8)
    torch.manual_seed(337)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = AutoencoderKLHunyuanVideo(
        block_out_channels=(16, 32, 32, 32),
        latent_channels=4,
        layers_per_block=1,
        norm_num_groups=8,
        scaling_factor=0.476986,
    )
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(
        compile_engine(weights, dict(model.config), "vae", height=2, debug=True)
    )
    assert engine is not None
    context = engine.create_execution_context()
    model = model.cuda().eval()
    expected = {}

    def hook(name):
        def capture(module, args, result):
            expected[name] = result.detach().cpu()

        return capture

    handles = [model.decoder.mid_block.register_forward_hook(hook("vae_mid"))]
    handles += [
        b.register_forward_hook(hook(f"vae_up_{i}")) for i, b in enumerate(model.decoder.up_blocks)
    ]
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        latent = torch.randn(1, 4, 2, 2, 2, device="cuda")
        expected["decoded"] = model.decode(latent / model.config.scaling_factor).sample.cpu()
        outputs = {
            engine.get_tensor_name(i): torch.empty(
                tuple(engine.get_tensor_shape(engine.get_tensor_name(i))), device="cuda"
            )
            for i in range(engine.num_io_tensors)
            if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        for name, value in {"latents": latent, **outputs}.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        for name, value in expected.items():
            actual = outputs[name].cpu()
            torch.testing.assert_close(actual, value, atol=5e-5, rtol=5e-5)
            print(name, float((actual - value).abs().max()), flush=True)
        assert outputs["decoded"].shape == (1, 3, 5, 16, 16)
    for h in handles:
        h.remove()
