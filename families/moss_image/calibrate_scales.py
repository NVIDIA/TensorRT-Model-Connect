# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer script: calibrate the static FP8 activation scales of the MOSS-Image DiT.

Runs the PyTorch ``MOSSImagePipeline`` reference (``tests/reference.py``) in BF16 over real
prompts at 1024 x 1024 and records the absolute maximum of the input of every quantizable DiT
projection over all denoising steps (classifier-free guidance on, both branches). The scale is
``amax / 448`` (max calibration, the statistic of ModelOpt ``FP8_DEFAULT_CFG``). A projection whose amax is above 20x the median of its kind is
written as ``null`` and stays BF16. Users never run this script: ``--quantization fp8`` reads the
packaged JSON.

    python -m families.moss_image.calibrate_scales /path/to/MOSS-Image-SFT prompts.txt \
        -o families/moss_image/data/moss-image-sft-scales.json
"""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

from .quantization import (
    FP8_E4M3_MAX,
    OUTLIER_FACTOR,
    model_key,
    projection_kind,
    projection_names,
    weight_sums,
)

LATENT_SHAPE = (1, 128, 64, 64)


def scales_from_amax(amax: dict[str, float]) -> dict[str, float | None]:
    """FP8 activation scales; ``None`` for a projection above ``OUTLIER_FACTOR`` x the median of its kind."""
    import numpy as np

    kinds: dict[str, list[float]] = {}
    for name, value in amax.items():
        kinds.setdefault(projection_kind(name), []).append(value)
    medians = {kind: float(np.median(values)) for kind, values in kinds.items()}
    result: dict[str, float | None] = {}
    for name, value in amax.items():
        if not value > 0 or value > OUTLIER_FACTOR * medians[projection_kind(name)]:
            result[name] = None
        else:
            result[name] = float(value) / FP8_E4M3_MAX
    return result


def calibrate(model_dir: Path, prompts: list[str], steps: int, guidance: float) -> dict[str, float]:
    import numpy as np
    import torch

    from .tests.reference import load_reference_pipeline

    pipe = load_reference_pipeline(model_dir)
    pipe.vae.to("cuda")
    pipe.text_encoder.to("cuda")
    pipe.transformer.to("cuda")
    pipe.to("cuda")
    transformer = pipe.transformer
    names = projection_names(len(transformer.layers))
    amax = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())

    def hook(name: str):
        def record(_module, args):
            amax[name] = max(amax[name], float(args[0].detach().abs().amax().float()))

        return record

    for name in names:
        modules[name].register_forward_pre_hook(hook(name))
    for index, prompt in enumerate(prompts):
        noise = np.random.default_rng(1000 + index).standard_normal(LATENT_SHAPE, dtype=np.float32)
        with torch.inference_mode():
            pipe(
                prompt=prompt,
                negative_prompt="",
                num_inference_steps=steps,
                guidance_scale=guidance,
                latents=torch.from_numpy(noise).to("cuda"),
                max_sequence_length=512,
                output_type="latent",
            )
    missing = [name for name, value in amax.items() if not value > 0]
    if missing:
        raise RuntimeError(f"no calibration data reached {missing[:4]}")
    return amax


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("prompts", type=Path, help="text file, one prompt per line")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=3.0)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args(argv)
    from .checkpoint import DIT_DIM, DIT_FFN_DIM, DIT_NUM_LAYERS, ComponentWeights

    prompts = [
        line.strip()
        for line in args.prompts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with ExitStack() as stack:
        sums = weight_sums(ComponentWeights(stack, args.model_dir, "transformer"))
    amax = calibrate(args.model_dir, prompts, args.steps, args.guidance)
    payload = {
        "model": model_key(DIT_DIM, DIT_NUM_LAYERS, DIT_FFN_DIM),
        "weight_abs_sums": sums,
        "calibration": f"{len(prompts)} prompts at 1024 x 1024, {args.steps} steps, guidance "
        f"{args.guidance}, max of |input| / 448",
        "scales": scales_from_amax(amax),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
