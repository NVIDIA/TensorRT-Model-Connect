# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unmodified upstream component forwards, including a nonzero joint DiT fixture."""

import json


def check_nonzero_sampling(root, runtime, native_build, tmp_path, pixel_atol, pixel_rtol):
    """Exercise native CFG and Euler updates when the synthetic prediction is nonzero."""
    import subprocess
    import numpy as np
    import torch
    from diffusers import ErnieImagePipeline
    from tensorrt_model_connect import BuildRequest, build

    pipe = ErnieImagePipeline.from_pretrained(root, torch_dtype=torch.float32)
    torch.manual_seed(383)
    with torch.no_grad():
        for name, value in pipe.transformer.named_parameters():
            if name.startswith(("final_linear.", "adaLN_modulation.1.")):
                value.normal_(0, 0.05)
    fixture = tmp_path / "nonzero-pipeline"
    pipe.save_pretrained(fixture, safe_serialization=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    requests = [
        dict(prompt="Hello world", negative_prompt="test", seed=42, num_steps=3, guidance_scale=4),
        dict(prompt="test", negative_prompt="Hello", seed=43, num_steps=7, guidance_scale=1),
    ]
    expected = []
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        for request in requests:
            expected.append(
                pipe(
                    request["prompt"],
                    negative_prompt=request["negative_prompt"],
                    height=64,
                    width=64,
                    num_inference_steps=request["num_steps"],
                    guidance_scale=request["guidance_scale"],
                    use_pe=False,
                    output_type="np",
                    generator=torch.Generator().manual_seed(request["seed"]),
                ).images[0]
            )
    del pipe
    torch.cuda.empty_cache()
    bundle = tmp_path / "nonzero-pipeline.bundle"
    build(BuildRequest(fixture, bundle, "ernie_image", "image_generation", "fp32"))
    inputs = tmp_path / "nonzero-requests.json"
    inputs.write_text(json.dumps(requests))
    result = subprocess.run(
        [str(native_build / "ernie_image_e2e"), str(bundle), str(runtime), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    for actual, reference in zip(
        json.loads(result.stdout.strip().splitlines()[-1]), expected, strict=True
    ):
        actual = np.asarray(actual, np.float32).reshape(64, 64, 3)
        print("nonzero sampling pixel error", float(np.max(np.abs(actual - reference))), flush=True)
        np.testing.assert_allclose(actual, reference, atol=pixel_atol, rtol=pixel_rtol)


def check_stages(root):
    import torch
    import tensorrt as trt
    from diffusers import AutoencoderKLFlux2, ErnieImageTransformer2DModel
    from transformers import GPT2Model
    from families.ernie_image.model import compile_engine

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)

    def engine(model, config, mode):
        weights = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
        e = runtime.deserialize_cuda_engine(compile_engine(weights, config, 128, mode))
        assert e is not None
        return e, e.create_execution_context()

    def run(pair, inputs):
        e, context = pair
        tensors = {k: v.cuda().contiguous() for k, v in inputs.items()}
        outputs = {}
        for i in range(e.num_io_tensors):
            name = e.get_tensor_name(i)
            if e.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(e.get_tensor_shape(name)), device="cuda")
        tensors.update(outputs)
        for name, value in tensors.items():
            assert context.set_tensor_address(name, value.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {k: v.cpu() for k, v in outputs.items()}

    def compare(actual, expected, name):
        print(name, float((actual - expected.cpu()).abs().max()), flush=True)
        torch.testing.assert_close(actual, expected.cpu(), atol=5e-5, rtol=5e-5)

    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        text = GPT2Model.from_pretrained(root / "text_encoder", attn_implementation="eager").eval()
        te = engine(text, text.config.to_dict(), "text")
        text.cuda()
        for count in (1, 7, 127):
            ids = (torch.arange(count, device="cuda")[None] * 7) % 32
            expected = text(ids, output_hidden_states=True).hidden_states[-2]
            padded = torch.zeros(1, 128, dtype=torch.int32)
            padded[:, :count] = ids.cpu().to(torch.int32)
            actual = run(te, {"input_ids": padded})["features"][:, :count]
            compare(actual, expected, f"text-{count}")
        config = json.loads((root / "transformer/config.json").read_text())
        torch.manual_seed(383)
        dit = ErnieImageTransformer2DModel.from_config(config).eval()
        # The real checkpoint has a zero output projection. Define a separate
        # nondegenerate unit fixture before comparing complete upstream forwards.
        for name, value in dit.named_parameters():
            if name.startswith(("final_linear.", "adaLN_modulation.1.")):
                value.normal_(0, 0.05)
        de = engine(dit, config, "dit")
        captured = {}
        dit.layers[-1].register_forward_hook(lambda _m, _a, out: captured.update(joint_hidden=out))
        dit.cuda()
        for count, time in ((1, 1000.0), (11, 500.0), (127, 125.0)):
            torch.manual_seed(count + 42)
            latent = torch.randn(1, 16, 4, 4, device="cuda")
            features = torch.randn(1, 128, 32, device="cuda")
            timestep = torch.tensor([time], device="cuda")
            lengths = torch.tensor([count], device="cuda")
            expected = dit(latent, timestep, features, lengths).sample
            mask = (torch.arange(128, device="cuda")[None] < count).float()
            actual = run(
                de, {"latents": latent, "timestep": timestep, "text": features, "text_mask": mask}
            )
            compare(
                actual["joint_hidden"], captured["joint_hidden"].transpose(0, 1), f"joint-{count}"
            )
            compare(actual["noise"], expected, f"noise-{count}")
            assert expected.std() > 0.01
        vae = AutoencoderKLFlux2.from_pretrained(root / "vae", torch_dtype=torch.float32).eval()
        ve = engine(vae, dict(vae.config), "decode")
        vae.cuda()
        for seed in (42, 43):
            packed = torch.randn(1, 16, 4, 4, generator=torch.Generator().manual_seed(seed)).cuda()
            unpacked = packed * torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + 1e-5)
            unpacked += vae.bn.running_mean.view(1, -1, 1, 1)
            unpacked = (
                unpacked.reshape(1, 4, 2, 2, 4, 4).permute(0, 1, 4, 2, 5, 3).reshape(1, 4, 8, 8)
            )
            expected = vae.decode(unpacked).sample
            actual = run(ve, {"latents": packed})
            compare(actual["vae_latents"], unpacked, f"unpack-{seed}")
            compare(actual["decoded"], expected, f"decoded-{seed}")
            compare(
                actual["pixels"],
                (expected / 2 + 0.5).clamp(0, 1).permute(0, 2, 3, 1),
                f"pixels-{seed}",
            )
