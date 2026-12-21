# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Matched-input checks for Allegro engines and two replayed Euler updates."""

import json
import struct
from pathlib import Path


class Engine:
    """Run an exact section of the E2E bundle with Torch-owned CUDA buffers."""

    def __init__(self, bundle: Path, section: str):
        import tensorrt as trt

        with bundle.open("rb") as file:
            assert file.read(8) == b"BUNDLE\x01\x00"
            (size,) = struct.unpack("<Q", file.read(8))
            assert 0 < size <= 100 * 1024 * 1024
            section_info = json.loads(file.read(size))["sections"][section + ".plan"]
            file.seek(section_info["offset"], 1)
            data = file.read(section_info["length"])
            assert len(data) == section_info["length"]
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(data)
        assert self.engine is not None, section
        self.context = self.engine.create_execution_context()
        assert self.context is not None, section

    def run(self, **inputs):
        import tensorrt as trt
        import torch

        buffers, outputs = {}, {}
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = {trt.int32: torch.int32, trt.float32: torch.float32}[
                self.engine.get_tensor_dtype(name)
            ]
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                data = inputs[name].to(device="cuda", dtype=dtype).contiguous()
                assert tuple(data.shape) == shape
            else:
                data = torch.empty(shape, device="cuda", dtype=dtype)
                outputs[name] = data
            buffers[name] = data
            assert self.context.set_tensor_address(name, data.data_ptr())
        stream = torch.cuda.current_stream()
        assert self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs


def _nrmse(native, reference):
    import torch

    assert native.shape == reference.shape
    assert torch.isfinite(native).all() and torch.isfinite(reference).all()
    reference = reference.float()
    denominator = reference.norm()
    assert denominator > 0
    return ((native.float() - reference).norm() / denominator).item()


def _matched_checks(bundle, model_dir, case, noise, late_state, native_schedule):
    import torch
    from diffusers import (
        AllegroTransformer3DModel,
        AutoencoderKLAllegro,
        EulerAncestralDiscreteScheduler,
    )
    from diffusers.models.embeddings import get_3d_rotary_pos_embed_allegro, get_timestep_embedding
    from diffusers.schedulers import scheduling_euler_ancestral_discrete as euler
    from pytest import MonkeyPatch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoTokenizer, T5EncoderModel

    dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    tokens = tokenizer(
        [case["prompt"].lower().strip(), case["negative_prompt"].lower().strip()],
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to("cuda")
    mask = tokens.attention_mask
    bias = (1 - mask.float()).reshape(2, 1, 1, 512) * -10000.0
    reference_encoder = (
        T5EncoderModel.from_pretrained(
            model_dir / "text_encoder", torch_dtype=torch.float32, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    encoded = reference_encoder(**tokens).last_hidden_state
    encoder = Engine(bundle, "text_encoder")
    actual_t5 = torch.cat(
        [
            encoder.run(input_ids=ids.unsqueeze(0), attention_bias=padding.unsqueeze(0))[
                "text_embeddings"
            ]
            for ids, padding in zip(tokens.input_ids, bias, strict=True)
        ]
    )
    t5_error = _nrmse(actual_t5, encoded)
    del encoder, reference_encoder, actual_t5
    torch.cuda.empty_cache()

    model = (
        AllegroTransformer3DModel.from_pretrained(
            model_dir / "transformer", torch_dtype=dtype, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    transformer = Engine(bundle, "transformer")
    frames, height, width = late_state.shape[-3:]
    grid = height // 2, width // 2
    ft, fh, fw, t, h, w = get_3d_rotary_pos_embed_allegro(
        96, ((0, 0), grid), grid, frames, (2.2, 2.0, 2.0), device=torch.device("cuda")
    )
    pos = torch.cartesian_prod(t.long(), h.long(), w.long()).T.reshape(3, 1, -1)
    rotary = ((ft, fh, fw), tuple(pos))
    conditioning = encoded.to(dtype)

    def expected(sample, timestep, index):
        with sdpa_kernel(
            [
                SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION,
                SDPBackend.CUDNN_ATTENTION,
            ]
        ):
            return model(
                hidden_states=sample,
                encoder_hidden_states=conditioning[index : index + 1],
                encoder_attention_mask=mask[index : index + 1],
                timestep=timestep.reshape(1),
                image_rotary_emb=rotary,
                return_dict=False,
            )[0]

    def actual(sample, timestep, index):
        embedding = get_timestep_embedding(
            timestep.reshape(1), 256, flip_sin_to_cos=True, downscale_freq_shift=0
        ).reshape(1, 1, 256)
        return transformer.run(
            hidden_states=sample,
            encoder_hidden_states=conditioning[index : index + 1],
            caption_bias=bias[index : index + 1],
            timestep_embedding=embedding,
        )["noise_pred"]

    start = torch.from_numpy(noise[0].copy()).to("cuda", dtype)
    dit_errors = []
    for value in (999.0, 499.5):
        step = torch.tensor(value, device="cuda")
        dit_errors.append(_nrmse(actual(start, step, 0), expected(start, step, 0)))

    scheduler = EulerAncestralDiscreteScheduler.from_pretrained(
        model_dir / "scheduler", local_files_only=True
    )
    scheduler.set_timesteps(case["num_steps"], device="cuda")
    first = len(scheduler.timesteps) - 2
    scheduler.set_begin_index(first)
    native_track = late_state.to("cuda", dtype)
    reference_track = native_track.clone()
    guidance = case["guidance_scale"]
    for index in range(first, len(scheduler.timesteps)):
        step = scheduler.timesteps[index]
        sigma, down, up = native_schedule[index]
        draw = torch.from_numpy(noise[index + 1].copy()).to("cuda", dtype)
        scaled = (native_track.float() / (sigma**2 + 1) ** 0.5).to(dtype)
        positive, negative = actual(scaled, step, 0), actual(scaled, step, 1)
        epsilon = (negative.double() + guidance * (positive.double() - negative)).float()
        native_track = (
            (native_track.double() + (down - sigma) * epsilon.double() + up * draw.double())
            .float()
            .to(dtype)
        )

        scaled = scheduler.scale_model_input(reference_track, step)
        positive, negative = expected(scaled, step, 0), expected(scaled, step, 1)
        epsilon = negative + guidance * (positive - negative)
        with MonkeyPatch.context() as patch:
            patch.setattr(euler, "randn_tensor", lambda *_args, **_kwargs: draw)
            reference_track = scheduler.step(epsilon, step, reference_track).prev_sample
    del actual, expected
    transformer = model = None
    torch.cuda.empty_cache()

    decoder = Engine(bundle, "vae")
    vae = (
        AutoencoderKLAllegro.from_pretrained(
            model_dir / "vae", torch_dtype=torch.float32, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    vae.enable_tiling()

    def tile(sample):
        return (sample[:, :, 8:14, 25:65, 60:100].float() / vae.config.scaling_factor).contiguous()

    def decode_reference(sample):
        return vae.decode(sample).sample.permute(0, 2, 1, 3, 4)

    identical = tile(start)
    vae_error = _nrmse(decoder.run(latents=identical)["frames"], decode_reference(identical))
    short_native = decoder.run(latents=tile(native_track))["frames"]
    short_reference = decode_reference(tile(reference_track))
    difference = (short_native / 2 + 0.5).clamp(0, 1) - (short_reference / 2 + 0.5).clamp(0, 1)
    assert torch.isfinite(difference).all()
    worst_mse = difference.square().mean(dim=(0, 1, 3, 4)).max()
    psnr = (-10 * torch.log10(worst_mse.clamp_min(1e-12))).item()
    return t5_error, max(dit_errors), vae_error, psnr


def matched_checks(*args):
    import torch

    matmul = torch.get_float32_matmul_precision()
    cudnn = torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.inference_mode():
            return _matched_checks(*args)
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn


def sailboat_health(frames):
    """Prompt-specific red-subject, blue-background and motion features."""
    import numpy as np

    # Sample the same spatial grid in every full frame for bounded CPU memory.
    colors = frames[:, ::4, ::4].astype(np.float32) / 255.0
    red, green, blue = np.moveaxis(colors, -1, 0)
    red_subject = (red > 0.28) & (red > 1.3 * green) & (red > 1.3 * blue)
    blue_region = (blue > 0.17) & (blue > 1.2 * red)
    rows = colors.shape[1]
    return {
        "red_fraction": float(np.median(red_subject.mean(axis=(1, 2)))),
        "blue_sky": float(np.median(blue_region[:, : rows // 4].mean(axis=(1, 2)))),
        "blue_water": float(np.median(blue_region[:, -rows // 3 :].mean(axis=(1, 2)))),
        "motion": float(np.median(np.abs(np.diff(colors, axis=0)).mean(axis=(1, 2, 3)))),
    }


SAILBOAT_BOUNDS = {
    "red_fraction": (0.003, 0.12),
    "blue_sky": (0.60, 1.0),
    "blue_water": (0.60, 1.0),
    "motion": (0.004, 0.13),
}


def sailboat_controls(reference):
    """Make RGB order and frozen-frame defects observable in the healthy clip."""
    import numpy as np

    return {
        "RGB-swapped": sailboat_health(reference[..., ::-1]),
        "frozen": sailboat_health(np.broadcast_to(reference[:1], reference.shape)),
    }
