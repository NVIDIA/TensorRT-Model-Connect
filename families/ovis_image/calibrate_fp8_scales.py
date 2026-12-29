# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the Ovis-Image flow transformer.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.ovis_image.calibrate_fp8_scales --model-dir <Ovis-Image checkpoint>

The tool loads the pipeline in PyTorch (bfloat16), puts a forward pre-hook on every
projection of the recipe (``quantization.projection_names``; for the single-block ``proj_out``
only its MLP half) and generates ``calibration_prompts()`` (128 prompts, 50 steps with
classifier-free guidance 5 and the empty negative prompt, 512 x 512, one seed per prompt)
while the hooks record ``max(abs(input))``. It stores ``max / 448`` under the model config key
(see ``quantization.scale_key``): one maximum over all prompts, steps and both guidance
passes. It needs a GPU and ``diffusers``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    SPLIT_SUFFIX,
    projection_names,
    scale_key,
)

# 32 scenes x 4 styles = 128 calibration prompts: people, animals, landscapes, objects, indoor
# and outdoor, day and night, text rendering.
_SCENES = (
    "A blacksmith hammers a glowing horseshoe in a dark workshop, sparks flying",
    "A woman in a yellow raincoat walks a dog along a wet cobblestone street",
    "A flock of flamingos takes off from a pink lagoon at sunrise",
    "A barista pours latte art into a white cup in a small corner cafe",
    "A hiker stands on a snowy mountain summit with both arms raised",
    "A koi pond with orange and white fish under floating lily pads",
    "An old man plays chess alone on a park bench in autumn",
    "A rocket on a launch pad at dawn, clouds of white smoke",
    "A fisherman casts a net from a wooden boat on a misty lake",
    "Children play football on a dusty field at golden hour",
    "A violin maker sands a spruce top in a sunlit workshop",
    "A tram in a narrow old town street, passengers in the windows",
    "A polar bear on drifting ice under the northern lights",
    "A potter shapes a clay vase on a spinning wheel, soft window light",
    "Terraced rice fields after the rain, workers in straw hats",
    "A jazz band in a smoky club, the saxophone player closes his eyes",
    "A surfer rides a large blue wave, spray behind the board",
    "A freight train in a desert canyon at noon, long shadows",
    "A librarian pushes a cart between tall shelves in a marble library",
    "A tiger in tall grass in the early morning mist",
    "A dancer in a red dress on an empty stage under a single spotlight",
    "A market vendor stacks oranges into a pyramid",
    "A cabin with a smoking chimney in a snowy spruce forest at dusk",
    "A mechanic repairs a motorcycle engine in a garage",
    "A butterfly on a child's outstretched hand in a green meadow",
    "A sailing ship in a storm, waves crashing over the deck",
    "A scientist in a white coat looks into a microscope",
    "A cherry blossom tree beside a quiet river, petals drifting",
    "A taxi in Times Square at night, reflections on the wet road",
    'A neon shop sign that reads "OPEN LATE" above a noodle bar',
    "A herd of wild horses gallops across a grassy plain",
    "A close-up portrait of an elderly woman with freckles and grey hair",
)
_STYLES = (
    "photorealistic, natural light, high detail",
    "cinematic lighting, shallow depth of field",
    "watercolor painting, soft pastel colors",
    "3D render, vivid colors, studio lighting",
)
_SIZE = 512
_STEPS = 50
_GUIDANCE = 5.0


def calibration_prompts() -> list[str]:
    """The 128 calibration prompts (every scene in every style), in a fixed order."""
    return [f"{scene}, {style}" for style in _STYLES for scene in _SCENES]


def _hook(maxima, name, start):
    def record(_module, inputs):
        value = inputs[0] if start is None else inputs[0][..., start:]
        maxima[name] = max(maxima[name], float(value.detach().abs().amax()))

    return record


def calibrate(model_dir: Path, prompts: int, report: Path | None = None) -> None:
    """Record the projection input maxima over the prompts and store the scales."""
    import torch
    from diffusers import OvisImagePipeline

    pipe = OvisImagePipeline.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    transformer = pipe.transformer
    config = transformer.config
    key = scale_key(config)
    names = projection_names(config.num_layers, config.num_single_layers)
    maxima = dict.fromkeys(names, 0.0)
    modules = dict(transformer.named_modules())
    handles = []
    for name in names:
        start = None
        path = name
        if name.endswith(SPLIT_SUFFIX):
            path = name[: -len(SPLIT_SUFFIX)]
            block = modules[path.rsplit(".", 1)[0]]
            start = modules[path].in_features - block.mlp_hidden_dim
        handles.append(modules[path].register_forward_pre_hook(_hook(maxima, name, start)))
    texts = calibration_prompts()[:prompts]
    with torch.inference_mode():
        for index, text in enumerate(texts):
            pipe(
                text,
                negative_prompt="",
                height=_SIZE,
                width=_SIZE,
                num_inference_steps=_STEPS,
                guidance_scale=_GUIDANCE,
                max_sequence_length=256,
                generator=torch.Generator(device="cpu").manual_seed(index),
            )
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
    print(f"wrote {len(scales)} scales for {key!r} to {path}")
    if report is not None:
        report.write_text(
            json.dumps({"key": key, "prompts": len(texts), "amax": maxima}, indent=1) + "\n"
        )


def main() -> None:
    """Parse the command line and run the calibration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=len(_SCENES) * len(_STYLES))
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    calibrate(args.model_dir, args.prompts, args.report)


if __name__ == "__main__":
    main()
