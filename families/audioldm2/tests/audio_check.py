# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw diffusion, VAE, vocoder and DDIM comparisons against upstream modules."""


def check_audio(precision="fp32"):
    """Compare tiny engines with upstream modules; 16-bit builds use a relative bound."""
    import torch
    import tensorrt as trt
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from diffusers import AudioLDM2UNet2DConditionModel, AutoencoderKL, DDIMScheduler
    from transformers import SpeechT5HifiGan, SpeechT5HifiGanConfig
    from families.audioldm2.model import compile_engine, component_precision, time_exponents

    torch.set_num_threads(8)
    torch.manual_seed(437)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models = {
        "unet": AudioLDM2UNet2DConditionModel(
            sample_size=16,
            in_channels=8,
            out_channels=8,
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
            up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            block_out_channels=(32, 64),
            layers_per_block=2,
            norm_num_groups=8,
            cross_attention_dim=((None, 24, 32), (None, 24, 32)),
            attention_head_dim=4,
        ),
        "vae": AutoencoderKL(
            in_channels=1,
            out_channels=1,
            latent_channels=8,
            down_block_types=("DownEncoderBlock2D",) * 3,
            up_block_types=("UpDecoderBlock2D",) * 3,
            block_out_channels=(32, 64, 64),
            norm_num_groups=8,
            layers_per_block=2,
            scaling_factor=0.4110932946205139,
        ),
        "vocoder": SpeechT5HifiGan(
            SpeechT5HifiGanConfig(
                model_in_dim=16,
                upsample_initial_channel=32,
                upsample_rates=[5, 2],
                upsample_kernel_sizes=[16, 4],
                resblock_kernel_sizes=[3, 7, 11],
                resblock_dilation_sizes=[[1, 3, 5]] * 3,
                normalize_before=False,
            )
        ),
    }
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {}
    for mode, model in models.items():
        c = model.config.to_dict() if hasattr(model.config, "to_dict") else dict(model.config)
        weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
        plan = compile_engine(
            weights,
            c,
            mode,
            capacity=16,
            height=16 if mode == "unet" else 4,
            width=8 if mode == "unet" else 4,
            frames=16,
            debug=True,
            precision=component_precision(mode, precision),
        )
        e = runtime.deserialize_cuda_engine(plan)
        assert e is not None
        engines[mode] = e, e.create_execution_context()
        models[mode] = model.cuda().eval()
    e = runtime.deserialize_cuda_engine(compile_engine({}, {}, "step", height=16, width=8))
    engines["step"] = e, e.create_execution_context()

    def run(mode, inputs):
        e, ctx = engines[mode]
        values = {k: v.cuda().contiguous() for k, v in inputs.items()}
        outputs = {
            e.get_tensor_name(i): torch.empty(
                tuple(e.get_tensor_shape(e.get_tensor_name(i))), device="cuda"
            )
            for i in range(e.num_io_tensors)
            if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        for name, value in {**values, **outputs}.items():
            assert ctx.set_tensor_address(name, value.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def compare(name, actual, expected):
        if precision != "fp32":
            expected = expected.cpu()
            error = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
            assert error <= 2e-2, (name, error)
            print(name, error, flush=True)
            return
        torch.testing.assert_close(actual, expected.cpu(), atol=5e-5, rtol=5e-5)
        print(name, float((actual - expected.cpu()).abs().max()), flush=True)

    def hook(store, name):
        def capture(m, a, o):
            store[name] = (o[0] if isinstance(o, tuple) else o).detach().cpu()

        return capture

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for length in (7, 16):
            model = models["unet"]
            expected = {}
            handles = [model.time_proj.register_forward_hook(hook(expected, "time_features"))]
            handles += [
                b.register_forward_hook(hook(expected, f"down_{i}"))
                for i, b in enumerate(model.down_blocks)
            ]
            handles += [model.mid_block.register_forward_hook(hook(expected, "mid"))]
            handles += [
                b.register_forward_hook(hook(expected, f"up_{i}"))
                for i, b in enumerate(model.up_blocks)
            ]
            sample = torch.randn(2, 8, 16, 8, device="cuda")
            language = torch.randn(2, 8, 24, device="cuda")
            text = torch.randn(2, 16, 32, device="cuda")
            mask = torch.ones(2, 16, device="cuda")
            mask[:, length:] = 0
            mask[0, 2] = 0
            time = torch.tensor([501.0, 1.0], device="cuda")
            expected["noise_prediction"] = model(
                sample, time, language, encoder_hidden_states_1=text, encoder_attention_mask_1=mask
            ).sample.cpu()
            actual = run(
                "unet",
                dict(
                    sample=sample,
                    timestep=time[:, None],
                    time_exponents=torch.from_numpy(time_exponents(32)),
                    language_hidden=language,
                    text_hidden=text,
                    text_mask=(mask[:, None, None] - 1) * 10000,
                ),
            )
            for name, value in expected.items():
                compare(name, actual[name], value)
            for h in handles:
                h.remove()
        model = models["vae"]
        expected = {}
        handles = [model.decoder.mid_block.register_forward_hook(hook(expected, "vae_mid"))]
        handles += [
            b.register_forward_hook(hook(expected, f"vae_up_{i}"))
            for i, b in enumerate(model.decoder.up_blocks)
        ]
        latent = torch.randn(1, 8, 4, 4, device="cuda")
        expected["spectrogram"] = model.decode(latent / model.config.scaling_factor).sample.cpu()
        actual = run("vae", dict(latents=latent))
        for name, value in expected.items():
            compare(name, actual[name], value)
        for h in handles:
            h.remove()
        mel = torch.randn(1, 16, 16, device="cuda")
        captured = {}

        def capture_post_input(module, arguments):
            captured["vocoder_post_input"] = arguments[0].detach().cpu()[:, :, :, None]

        handle = models["vocoder"].conv_post.register_forward_pre_hook(capture_post_input)
        expected = models["vocoder"](mel)
        actual = run("vocoder", dict(spectrogram=mel[:, None]))
        compare("vocoder_post_input", actual["vocoder_post_input"], captured["vocoder_post_input"])
        compare("waveform", actual["waveform"], expected)
        handle.remove()
        scheduler = DDIMScheduler(
            beta_start=0.0015,
            beta_end=0.0195,
            beta_schedule="scaled_linear",
            clip_sample=False,
            set_alpha_to_one=False,
            steps_offset=1,
        )
        scheduler.set_timesteps(2)
        latent = torch.randn(1, 8, 16, 8, device="cuda")
        u, c = torch.randn_like(latent), torch.randn_like(latent)
        for t in scheduler.timesteps:
            prev = int(t) - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
            alpha = scheduler.alphas_cumprod[t]
            prior = scheduler.alphas_cumprod[prev] if prev >= 0 else scheduler.final_alpha_cumprod
            expected = scheduler.step(u + 3.5 * (c - u), t, latent, eta=0).prev_sample

            def scalar(v):
                return torch.tensor([[[[float(v)]]]])

            actual = run(
                "step",
                dict(
                    latents=latent,
                    unconditional=u,
                    conditional=c,
                    alpha=scalar(alpha),
                    previous_alpha=scalar(prior),
                    guidance=scalar(3.5),
                ),
            )
            compare("DDIM step", actual["next_latents"], expected)
