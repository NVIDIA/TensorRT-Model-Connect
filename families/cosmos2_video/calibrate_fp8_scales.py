# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Cosmos Predict2 denoiser.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.cosmos2_video.calibrate_fp8_scales \\
        --model-dir <diffusers Cosmos Predict2 checkpoint> --image-dir <RGB images>

The tool loads the text encoder, the video encoder and the transformer in PyTorch (bf16,
the build precision), puts a forward pre-hook on the listed projections of every block
(``quantization.PROJECTIONS``) and runs the family's sampling loop (the same math as the
native runtime) at the build profile (128 x 128, five frames) for every prompt of
``calibration_prompts()``: one image per prompt (center crop of the image directory, in
name order, repeated as needed), 4, 8 and 32 steps with guidance 3 and an empty negative
prompt, one seed per run. The hooks record ``max(abs(input))``; the tool stores
``max / 448`` under the model config key (see ``quantization.scale_key``): one maximum over
all runs and steps. It needs a GPU and ``diffusers``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projection_names, scale_key

_PROMPTS = (
    "A red sports car drives along a coastal highway at sunset, waves crashing below.",
    "A golden retriever runs across a grassy park chasing a frisbee.",
    "Slow aerial shot over a dense green forest with mist rising between the trees.",
    "A chef chops vegetables quickly on a wooden cutting board in a busy kitchen.",
    "Rain falls on a city street at night, neon signs reflecting in the puddles.",
    "A robot arm picks up a blue cube from a table and places it in a box.",
    "Waves roll onto a sandy beach while the camera slowly pans to the right.",
    "A hot air balloon rises over a valley of colorful fields in the morning.",
    "A cat stretches on a windowsill and looks outside at falling snow.",
    "Time-lapse of clouds moving over snowy mountain peaks.",
    "A cyclist rides through a narrow cobblestone street in an old European town.",
    "Close-up of a hand pouring milk into a cup of coffee, swirling patterns forming.",
    "A train crosses a stone bridge over a river in the countryside.",
    "Fireworks explode over a harbor, lighting up the boats and the water.",
    "A child builds a sandcastle on the beach while the tide comes in.",
    "A drone flies through a canyon with red rock walls on both sides.",
)
_STEPS = (4, 8, 32)
_GUIDANCE = 3.0
_SIZE = 128
_FRAMES = 5
_LENGTH = 64


def calibration_prompts() -> list[str]:
    """The calibration prompts, in a fixed order."""
    return list(_PROMPTS)


def load_images(directory: Path, count: int):
    """``count`` center-cropped ``_SIZE`` x ``_SIZE`` RGB images (uint8 HWC), in name order."""
    import numpy as np
    from PIL import Image

    paths = sorted(
        path for path in directory.iterdir() if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not paths:
        raise FileNotFoundError(f"no PNG or JPEG images in {directory}")
    images = []
    for index in range(count):
        image = Image.open(paths[index % len(paths)]).convert("RGB")
        side = min(image.size)
        left, top = (image.width - side) // 2, (image.height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize(
            (_SIZE, _SIZE), Image.BICUBIC
        )
        images.append(np.asarray(image, dtype=np.uint8))
    return images


def calibrate(model_dir: Path, image_dir: Path, prompts: int, report: Path | None = None) -> None:
    """Record the projection input maxima over the calibration runs and store the scales."""
    import torch
    from diffusers import (
        AutoencoderKLWan,
        CosmosTransformer3DModel,
        FlowMatchEulerDiscreteScheduler,
    )
    from transformers import AutoTokenizer, T5EncoderModel

    from .graphs import TextEncoder

    dtype, device = torch.bfloat16, torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(model_dir / "tokenizer", local_files_only=True)
    text = TextEncoder(
        T5EncoderModel.from_pretrained(
            model_dir / "text_encoder", dtype=dtype, local_files_only=True
        )
    ).to(device)
    vae = AutoencoderKLWan.from_pretrained(
        model_dir / "vae", torch_dtype=dtype, local_files_only=True
    ).to(device)
    transformer = CosmosTransformer3DModel.from_pretrained(
        model_dir / "transformer", torch_dtype=dtype, local_files_only=True
    ).to(device)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        model_dir / "scheduler", local_files_only=True
    )
    key = scale_key(transformer.config)
    names = projection_names(transformer.config.num_layers)
    maxima = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())

    def hook(name):
        def record(_module, inputs):
            maxima[name] = max(maxima[name], float(inputs[0].detach().abs().amax()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]

    def encode(prompt):
        tokens = tokenizer(
            prompt, max_length=_LENGTH, padding="max_length", truncation=True, return_tensors="pt"
        )
        return text(tokens.input_ids.to(device), tokens.attention_mask.to(device))

    means = torch.tensor(vae.config.latents_mean, device=device)[None, :, None, None, None]
    stds = torch.tensor(vae.config.latents_std, device=device)[None, :, None, None, None]
    sigma_data, sigma_max = scheduler.config.sigma_data, scheduler.config.sigma_max
    texts = calibration_prompts()[:prompts]
    images = load_images(image_dir, len(texts))
    runs = 0
    with torch.inference_mode():
        negative = encode("")
        for index, (prompt, image) in enumerate(zip(texts, images, strict=True)):
            context = encode(prompt)
            pixels = torch.from_numpy(image).to(device, torch.float32) / 255
            video = (pixels.permute(2, 0, 1)[None, :, None] * 2 - 1).repeat(1, 1, _FRAMES, 1, 1)
            posterior = vae.encode(video.to(dtype)).latent_dist
            for steps in _STEPS:
                generator = torch.Generator(device=device).manual_seed(index * 100 + steps)
                noise = torch.randn((2, *posterior.mean.shape), generator=generator, device=device)
                mean, std = posterior.mean.float(), posterior.std.float()
                conditioning = (mean + std * noise[0] - means) / stds * sigma_data
                latents = noise[1] * sigma_max
                indicator = torch.zeros(1, 1, latents.shape[2], 1, 1, device=device)
                indicator[:, :, 0] = 1
                mask = indicator.expand(1, 1, *latents.shape[2:]).contiguous()
                padding = torch.zeros(1, 1, _SIZE, _SIZE, device=device, dtype=dtype)
                scheduler.set_timesteps(sigmas=torch.linspace(0, 1, steps, dtype=torch.float64))
                sigmas = scheduler.sigmas.tolist()
                sigmas[-1] = sigmas[-2]
                for step in range(steps):
                    if sigmas[step] == sigmas[step + 1]:
                        continue
                    sigma = sigmas[step]
                    t = sigma / (sigma + 1)
                    hidden = indicator * conditioning + (1 - indicator) * latents * (1 - t)
                    time = indicator * (0.0001 / 1.0001) + (1 - indicator) * t

                    def predict(embeds):
                        value = transformer(
                            hidden_states=hidden.to(dtype),
                            timestep=time.to(dtype),
                            encoder_hidden_states=embeds,
                            condition_mask=mask.to(dtype),
                            padding_mask=padding,
                            fps=16,
                            return_dict=False,
                        )[0].float()
                        denoised = (1 - t) * latents - t * value
                        return indicator * conditioning + (1 - indicator) * denoised

                    denoised = predict(context)
                    denoised = denoised + _GUIDANCE * (denoised - predict(negative))
                    latents = latents + (sigmas[step + 1] - sigma) * ((latents - denoised) / sigma)
                runs += 1
            print(f"calibrated prompt {index + 1}/{len(texts)}", flush=True)
    for handle in handles:
        handle.remove()

    scales = {}
    for name, amax in maxima.items():
        if not amax > 0:
            raise RuntimeError(f"{name} saw no non-zero activation")
        scales[name] = amax / FP8_E4M3_MAX
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = scales
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} from {runs} runs to {path}")
    if report is not None:
        report.write_text(json.dumps({"key": key, "runs": runs, "amax": maxima}, indent=1) + "\n")


def main() -> None:
    """Parse the command line and run the calibration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=len(_PROMPTS))
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    calibrate(args.model_dir, args.image_dir, args.prompts, args.report)


if __name__ == "__main__":
    main()
