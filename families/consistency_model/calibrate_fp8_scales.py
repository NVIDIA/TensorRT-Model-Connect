# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer step: calibrate the static FP8 activation scales of the consistency-model UNet.

Runs the one-step Diffusers FP32 pipeline over ``--samples`` random class and noise pairs,
records the largest absolute input of every quantized convolution (see
``quantization.is_quantized``) and writes ``max / 448`` into ``fp8_activation_scales.json``
under the key of the UNet model config. Users never run this; builds read the committed file.

    python -m families.consistency_model.calibrate_fp8_scales --model-dir <checkpoint>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from families.consistency_model import quantization

# Calibration noise seeds start here and classes come from CLASS_SEED; tests use other seeds.
SEED_OFFSET = 50_000
CLASS_SEED = 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / quantization.ACTIVATION_SCALES_FILENAME,
    )
    return parser.parse_args(argv)


def calibrate(pipeline, samples, device="cuda"):
    """``max(abs(input)) / 448`` of each quantized UNet convolution over ``samples`` images."""
    import torch

    names = sorted(quantization.quantized_weights(pipeline.unet))
    amax = dict.fromkeys(names, 0.0)
    modules = dict(pipeline.unet.named_modules())
    hooks = []
    for name in names:

        def record(module, inputs, name=name):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        hooks.append(modules[name].register_forward_pre_hook(record))
    size = pipeline.unet.config.sample_size
    classes = np.random.default_rng(CLASS_SEED)
    try:
        with torch.inference_mode():
            for index in range(samples):
                noise = np.random.default_rng(SEED_OFFSET + index).standard_normal(
                    (1, 3, size, size), dtype=np.float32
                )
                pipeline(
                    batch_size=1,
                    class_labels=int(classes.integers(pipeline.unet.config.num_class_embeds)),
                    num_inference_steps=1,
                    latents=torch.from_numpy(noise).to(device),
                    output_type="np",
                )
    finally:
        for hook in hooks:
            hook.remove()
    return {name: value / quantization.FP8_E4M3_MAX for name, value in amax.items()}


def main(argv=None):
    import torch
    from diffusers import ConsistencyModelPipeline

    args = parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = ConsistencyModelPipeline.from_pretrained(
        args.model_dir, local_files_only=True, torch_dtype=torch.float32
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    scales = calibrate(pipeline, args.samples)
    table = json.loads(args.output.read_text()) if args.output.is_file() else {}
    key = quantization.scale_key(pipeline.unet.config)
    table[key] = scales
    args.output.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    print(f"wrote {len(scales)} scales for {key} to {args.output}")


if __name__ == "__main__":
    main()
