# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Raw refiner, joint attention, dual blocks and single blocks with padded queries."""


def check_transformer():
    import torch
    import tensorrt as trt
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from diffusers import HunyuanVideoTransformer3DModel
    from families.hunyuan_video.model import compile_engine
    from families.hunyuan_video.transformer import exponent_inputs

    torch.set_num_threads(8)
    torch.manual_seed(337)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = HunyuanVideoTransformer3DModel(
        in_channels=4,
        out_channels=4,
        num_attention_heads=2,
        attention_head_dim=16,
        num_layers=2,
        num_single_layers=2,
        num_refiner_layers=2,
        mlp_ratio=2,
        text_embed_dim=24,
        pooled_projection_dim=12,
        rope_axes_dim=(4, 6, 6),
        guidance_embeds=True,
    )
    config = dict(model.config)
    weights = {k: v.detach().numpy().copy() for k, v in model.state_dict().items()}
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(
        compile_engine(weights, config, "transformer", height=4, frames=2, capacity=6, debug=True)
    )
    assert engine is not None
    context = engine.create_execution_context()
    model = model.cuda().eval()

    def call(inputs):
        inputs = {k: v.cuda().contiguous() for k, v in inputs.items()}
        outputs = {
            engine.get_tensor_name(i): torch.empty(
                tuple(engine.get_tensor_shape(engine.get_tensor_name(i))), device="cuda"
            )
            for i in range(engine.num_io_tensors)
            if engine.get_tensor_mode(engine.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT
        }
        for name, value in {**inputs, **outputs}.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def hook(store, name, kind=None):
        def capture(module, args, result):
            if kind == "pair":
                store[name] = result[0].detach().cpu()
                store[name.replace("_", "_context_", 1)] = result[1].detach().cpu()
            else:
                store[name] = result.detach().cpu()

        return capture

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for length in (3, 6):
            expected = {}
            handles = []
            handles.append(
                model.x_embedder.register_forward_hook(hook(expected, "patch_embedding"))
            )
            handles.append(
                model.time_text_embed.register_forward_hook(hook(expected, "conditioning"))
            )
            handles += [
                b.register_forward_hook(hook(expected, f"refiner_{i}"))
                for i, b in enumerate(model.context_embedder.token_refiner.refiner_blocks)
            ]
            handles += [
                b.register_forward_hook(hook(expected, f"dual_{i}", "pair"))
                for i, b in enumerate(model.transformer_blocks)
            ]
            handles += [
                b.register_forward_hook(hook(expected, f"single_{i}", "pair"))
                for i, b in enumerate(model.single_transformer_blocks)
            ]
            sample = torch.randn(1, 4, 2, 4, 4, device="cuda")
            text = torch.randn(1, 6, 24, device="cuda")
            mask = torch.ones(1, 6, device="cuda")
            mask[:, length:] = 0
            pooled = torch.randn(1, 12, device="cuda")
            timestep = torch.tensor([501.0], device="cuda")
            guidance = torch.tensor([6000.0], device="cuda")
            expected["noise"] = model(sample, timestep, text, mask, pooled, guidance).sample.cpu()
            te, re = exponent_inputs(config)
            actual = call(
                dict(
                    sample=sample,
                    timestep=timestep,
                    text_hidden=text,
                    text_mask=mask,
                    pooled_projection=pooled,
                    guidance=guidance,
                    time_exponents=torch.from_numpy(te),
                    rope_exponents=torch.from_numpy(re),
                )
            )
            for name, value in expected.items():
                torch.testing.assert_close(actual[name], value, atol=5e-5, rtol=5e-5)
                print(name, length, float((actual[name] - value).abs().max()), flush=True)
            for h in handles:
                h.remove()
