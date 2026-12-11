# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unmodified full published Echo pipeline, with the declared portable RNG."""

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch


def noises(seed, video_shape, audio_shape):
    """One continuous SplitMix64/scalar Box-Muller stream, video then audio."""
    mask = (1 << 64) - 1

    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & mask
        value = seed
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        return ((value >> 11) + 0.5) * 2.0**-53

    result = []
    for _ in range(8):
        for shape in (video_shape, audio_shape):
            values = []
            for _ in range(math.prod(shape)):
                u, v = uniform(), uniform()
                values.append(math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
            result.append(np.asarray(values, dtype=np.float32).reshape(shape))
    return result


def generate(directory, source, prompt, seed):
    for package in ("ltx-core", "ltx-pipelines", "ltx-distillation"):
        sys.path.insert(0, str(source / "echo_longvideo" / package / "src"))
    from ltx_pipelines.utils.model_ledger import ModelLedger
    from ltx_distillation.models.ltx_wrapper import LTX2DiffusionWrapper
    from ltx_distillation.models.vae_wrapper import create_vae_wrappers
    from ltx_distillation.inference.memory_bidirectional_pipeline import (
        BidirectionalR2VInferencePipeline,
    )
    from ltx_distillation.utils import (
        add_noise,
        compute_latent_shapes,
        fit_audio_to_video_frames,
        normalize_audio_waveform_for_media,
    )

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    checkpoint = str(directory / "echo15_full_dmd/model.safetensors")

    def ledger():
        # This is the published direct-device loader. Forward methods are unchanged.
        return ModelLedger(
            dtype=torch.float32,
            device=device,
            checkpoint_path=checkpoint,
            gemma_root_path=str(directory / "gemma"),
        )

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    encoder = ledger().language_only_text_encoder().eval()
    if encoder.tokenizer.max_length != 1024:
        raise RuntimeError("joy_echo source changed its text profile")
    with torch.inference_mode():
        hidden, mask = encoder.encode_batch([prompt])
        hidden = tuple(value.cpu() for value in hidden)
        mask = mask.cpu()
    del encoder
    release()
    processor = ledger().gemma_embeddings_processor().eval()
    with torch.inference_mode():
        result = processor.process_hidden_states(
            tuple(value.cuda() for value in hidden), mask.cuda(), padding_side="left"
        )
        condition = {
            "video_context": result.video_encoding.cpu(),
            "audio_context": result.audio_encoding.cpu(),
            "attention_mask": result.attention_mask.cpu(),
        }
    del processor, hidden, mask, result
    release()
    generator = LTX2DiffusionWrapper(
        model=ledger().transformer(), video_height=256, video_width=256
    ).eval()
    sigmas = torch.tensor(
        [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0],
        device=device,
        dtype=torch.float32,
    )
    pipeline = BidirectionalR2VInferencePipeline(generator, add_noise, sigmas)
    video_shape, audio_shape = compute_latent_shapes(
        num_frames=9, video_height=256, video_width=256, video_fps=25.0
    )
    if video_shape != [1, 2, 128, 8, 8] or audio_shape != [1, 9, 128]:
        raise RuntimeError("joy_echo source changed latent geometry")
    arrays = noises(seed, video_shape, audio_shape)
    count = 0

    def take(shape, dtype, device):
        nonlocal count
        if count >= len(arrays) or tuple(shape) != arrays[count].shape or dtype != torch.float32:
            raise RuntimeError("joy_echo source requested unexpected noise")
        value = torch.from_numpy(arrays[count].copy()).to(device=device, dtype=dtype)
        count += 1
        return value

    def randn(*shape, **kwargs):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = shape[0]
        return take(shape, kwargs.get("dtype", torch.float32), kwargs.get("device", "cpu"))

    def randn_like(value, **kwargs):
        return take(
            value.shape, kwargs.get("dtype", value.dtype), kwargs.get("device", value.device)
        )

    with (
        torch.inference_mode(),
        patch("torch.randn", side_effect=randn),
        patch("torch.randn_like", side_effect=randn_like),
    ):
        video, audio = pipeline.generate(
            video_shape=tuple(video_shape),
            audio_shape=tuple(audio_shape),
            conditional_dict={k: v.cuda() for k, v in condition.items()},
            seed=seed,
        )
    if count != 16:
        raise RuntimeError("joy_echo source changed its DMD noise lifecycle")
    video, audio = video.cpu(), audio.cpu()
    del generator, pipeline, condition
    release()
    video_vae, audio_vae = create_vae_wrappers(
        checkpoint_path=checkpoint,
        device=torch.device("cpu"),
        dtype=torch.float32,
        with_video_encoder=False,
        with_audio_encoder=False,
        decoder_device=device,
    )
    video_vae.eval()
    audio_vae.eval()
    with torch.inference_mode():
        frames = video_vae.decode_to_pixel(video.cuda()).cpu().permute(0, 2, 3, 4, 1)[0]
        waveform = normalize_audio_waveform_for_media(audio_vae.decode_to_waveform(audio.cuda()))
        waveform = fit_audio_to_video_frames(
            waveform, sample_rate=48000, video_frames=9, video_fps=25.0
        ).cpu()
    return frames.numpy(), waveform.transpose(0, 1).contiguous().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    frames, audio = generate(args.checkpoint, args.source, data["prompt"], data["seed"])
    np.savez(args.output, video=frames, audio=audio)


if __name__ == "__main__":
    main()
