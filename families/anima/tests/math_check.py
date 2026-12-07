# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3, text conditioner and Cosmos stage comparisons under strict FP32."""


def check_stages():
    import torch
    import tensorrt as trt
    from transformers import Qwen3Config, Qwen3Model
    from diffusers import AnimaTextConditioner, CosmosTransformer3DModel
    from families.anima.model import compile_engine

    torch.set_num_threads(8)
    torch.manual_seed(417)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def make(model, config, mode):
        weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
        engine = runtime.deserialize_cuda_engine(
            compile_engine(
                weights,
                config,
                mode,
                capacity=16,
                latent_side=8,
                conditioning_length=32,
                debug=True,
            )
        )
        assert engine is not None
        return engine, engine.create_execution_context()

    def run(pair, source):
        e, ctx = pair
        values = {k: v.cuda().contiguous() for k, v in source.items()}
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
        def capture(_module, _args, result):
            captured[name] = result.detach().clone()

        return capture

    c = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        rope_parameters=dict(rope_type="default", rope_theta=1000000.0),
    )
    c._attn_implementation = "eager"
    text = Qwen3Model(c).eval()
    for i, layer in enumerate(text.layers):
        layer.register_forward_hook(hook(f"text_layer_{i}"))
    te = make(text, c.to_dict(), "text")
    text = text.cuda()
    with torch.inference_mode():
        for length in (1, 7, 16):
            ids = torch.randint(3, 64, (1, 16), device="cuda")
            mask = torch.zeros(1, 16, device="cuda")
            mask[:, :length] = 1
            ref = (
                text(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
                * mask[..., None]
            )
            actual = run(te, dict(input_ids=ids.int(), attention_mask=mask))
            for i in range(3):
                compare(
                    actual[f"text_layer_{i}"][:, :length],
                    captured[f"text_layer_{i}"][:, :length],
                    f"text-{i}-{length}",
                )
            compare(actual["text_hidden"], ref, f"text-output-{length}")
    cond = AnimaTextConditioner(
        source_dim=32,
        target_dim=16,
        model_dim=24,
        num_layers=3,
        num_attention_heads=3,
        mlp_ratio=2,
        target_vocab_size=64,
        min_sequence_length=32,
    ).eval()
    for i, layer in enumerate(cond.blocks):
        layer.register_forward_hook(hook(f"conditioner_layer_{i}"))
    ce = make(cond, dict(cond.config), "conditioner")
    cond = cond.cuda()
    with torch.inference_mode():
        for source_length, target_length in ((7, 3), (16, 11), (1, 16)):
            source = torch.randn(1, 16, 32, device="cuda")
            ids = torch.randint(0, 64, (1, 16), device="cuda")
            sm, tm = torch.zeros(1, 16, device="cuda"), torch.zeros(1, 16, device="cuda")
            sm[:, :source_length] = 1
            tm[:, :target_length] = 1
            ref = cond(
                source_hidden_states=source,
                target_input_ids=ids,
                source_attention_mask=sm,
                target_attention_mask=tm,
            )
            actual = run(
                ce, dict(source_hidden=source, target_ids=ids.int(), source_mask=sm, target_mask=tm)
            )
            for i in range(3):
                compare(
                    actual[f"conditioner_layer_{i}"],
                    captured[f"conditioner_layer_{i}"],
                    f"conditioner-{i}-{source_length}-{target_length}",
                )
            compare(actual["conditioning"], ref, f"conditioning-{source_length}-{target_length}")
    cosmos = CosmosTransformer3DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=12,
        num_layers=3,
        mlp_ratio=2,
        text_embed_dim=16,
        adaln_lora_dim=8,
        max_size=(8, 8, 8),
        patch_size=(1, 2, 2),
        rope_scale=(1, 4, 4),
        extra_pos_embed_type=None,
    ).eval()
    for i, layer in enumerate(cosmos.transformer_blocks):
        layer.register_forward_hook(hook(f"denoiser_layer_{i}"))
    cosmos.patch_embed.register_forward_hook(hook("patch_embedding"))
    de = make(cosmos, dict(cosmos.config), "denoiser")
    cosmos = cosmos.cuda()
    with torch.inference_mode():
        for time in (1.0, 0.75, 0.01):
            latent = torch.randn(1, 4, 1, 8, 8, device="cuda")
            context = torch.randn(1, 32, 16, device="cuda")
            timestep = torch.tensor([time], device="cuda")
            ref = cosmos(
                hidden_states=latent,
                encoder_hidden_states=context,
                timestep=timestep,
                padding_mask=torch.zeros(1, 1, 64, 64, device="cuda"),
            ).sample
            actual = run(de, dict(latents=latent, timestep=timestep, conditioning=context))
            compare(
                actual["patch_embedding"],
                captured["patch_embedding"].flatten(1, 3),
                f"patch-{time}",
            )
            for i in range(3):
                compare(
                    actual[f"denoiser_layer_{i}"],
                    captured[f"denoiser_layer_{i}"],
                    f"denoiser-{i}-{time}",
                )
            compare(actual["noise"], ref, f"noise-{time}")


def check_vae():
    import torch
    import tensorrt as trt
    from diffusers import AutoencoderKLQwenImage
    from families.anima.model import compile_engine

    torch.manual_seed(1417)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=1,
        latents_mean=[0] * 4,
        latents_std=[1] * 4,
    ).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(
        compile_engine(weights, dict(model.config), "vae", latent_side=4, debug=True)
    )
    assert engine is not None
    context = engine.create_execution_context()
    captured = {}

    def hook(name):
        def capture(_m, _a, r):
            captured[name] = r.detach().clone()

        return capture

    model.decoder.conv_in.register_forward_hook(hook("vae_embedding"))
    model.decoder.mid_block.register_forward_hook(hook("vae_mid"))
    for i, layer in enumerate(model.decoder.up_blocks):
        layer.register_forward_hook(hook(f"vae_up_{i}"))
    model = model.cuda()
    with torch.inference_mode():
        for scale in (0.1, 1.0):
            latent = torch.randn(1, 4, 1, 4, 4, device="cuda") * scale
            expected = model.decode(latent).sample
            values = {"latent_input": latent}
            outputs = {
                engine.get_tensor_name(i): torch.empty(
                    tuple(engine.get_tensor_shape(engine.get_tensor_name(i))), device="cuda"
                )
                for i in range(engine.num_io_tensors)
                if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
            }
            values.update(outputs)
            for k, v in values.items():
                assert context.set_tensor_address(k, v.data_ptr())
            assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            for name, tensor in outputs.items():
                reference = expected if name == "decoded" else captured[name].squeeze(2)
                print(name, scale, float((tensor - reference).abs().max()), flush=True)
                torch.testing.assert_close(tensor, reference, atol=5e-5, rtol=5e-5)


def check_step_and_latent_transform():
    import torch
    import tensorrt as trt
    from diffusers import AutoencoderKLQwenImage
    from families.anima.model import compile_engine

    torch.manual_seed(2417)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))

    def run(plan, source):
        engine = runtime.deserialize_cuda_engine(plan)
        assert engine is not None
        ctx = engine.create_execution_context()
        values = {k: v.cuda().contiguous() for k, v in source.items()}
        outputs = {
            engine.get_tensor_name(i): torch.empty(
                tuple(engine.get_tensor_shape(engine.get_tensor_name(i))), device="cuda"
            )
            for i in range(engine.num_io_tensors)
            if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        values.update(outputs)
        for k, v in values.items():
            assert ctx.set_tensor_address(k, v.data_ptr())
        assert ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    latent, cond, uncond = [torch.randn(1, 16, 1, 8, 8) for _ in range(3)]
    dt = torch.full((1, 1, 1, 1, 1), -0.25)
    guidance = torch.full((1, 1, 1, 1, 1), 4.0)
    actual = run(
        compile_engine({}, {}, "step"),
        dict(latents=latent, conditional=cond, unconditional=uncond, dt=dt, guidance=guidance),
    )["next_latents"]
    expected = latent + dt * (uncond + guidance * (cond - uncond))
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)
    model = AutoencoderKLQwenImage(
        base_dim=8,
        z_dim=4,
        dim_mult=[1, 2, 4, 4],
        num_res_blocks=1,
        latents_mean=[-0.3, 0.2, 0.5, -0.1],
        latents_std=[0.5, 1.2, 0.7, 1.5],
    ).eval()
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    plan = compile_engine(
        weights, dict(model.config), "vae", latent_side=4, apply_unnormalization=True
    )
    normalized = torch.randn(1, 4, 1, 4, 4)
    actual = run(plan, dict(latent_input=normalized))["decoded"]
    model = model.cuda()
    mean = torch.tensor(model.config.latents_mean, device="cuda").reshape(1, 4, 1, 1, 1)
    std = torch.tensor(model.config.latents_std, device="cuda").reshape(1, 4, 1, 1, 1)
    with torch.inference_mode():
        expected = model.decode(normalized.cuda() * std + mean).sample.cpu()
    torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)
