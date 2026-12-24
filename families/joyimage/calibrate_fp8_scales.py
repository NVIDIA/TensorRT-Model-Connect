# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the JoyImage denoiser.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.joyimage.calibrate_fp8_scales --model-dir <JoyImage checkpoint>

The tool loads the Diffusers pipeline in PyTorch (bfloat16), puts a forward pre-hook on the
eight projections of every double-stream block (``quantization.PROJECTIONS``) and runs the
edits of ``CALIBRATION_EDITS`` (real photos from a pinned revision of the public
``huggingface/documentation-images`` dataset, 1024 x 1024, all 40 steps, guidance 4, one
seed per edit) while the hooks record ``max(abs(input))``, the statistic of ModelOpt's max
calibration. It stores ``max / 448`` under the model config key (see
``quantization.scale_key``): one maximum over all edits, steps and both guidance branches.
It needs a GPU, ``diffusers`` and network access to the Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projection_names, scale_key


IMAGE_REPO = "huggingface/documentation-images"
IMAGE_REVISION = "d3e9214c438c67654b77e4d7238939f53070c087"
# (source image in IMAGE_REPO, edit instruction): portraits, animals, objects, indoor and
# outdoor scenes, paintings; recolor, add, remove, replace, restyle and text edits.
CALIBRATION_EDITS = (
    ("diffusers/astronaut.jpg", "Replace the background with a busy city street at night."),
    ("diffusers/cat.png", "Make the cat wear a small red knitted hat."),
    ("diffusers/dreambooth_backpack_01.jpg", "Change the color of the backpack to bright yellow."),
    ("diffusers/gligen/bigben.jpg", "Turn the scene into a snowy winter evening."),
    (
        "diffusers/gligen/livingroom_modern.png",
        "Add a large green plant in a white pot next to the sofa.",
    ),
    ("diffusers/grumpy.jpg", "Convert the image into a watercolor painting."),
    ("diffusers/guitar-man.png", "Change the guitar into a violin."),
    ("diffusers/person.png", "Make the person smile and add sunglasses."),
    ("diffusers/penguin.png", "Put the penguin on a sandy tropical beach."),
    ("diffusers/landscape.png", "Add a hot air balloon in the sky."),
    (
        "diffusers/input_image_vermeer.png",
        "Change the style to a modern comic book illustration.",
    ),
    ("diffusers/svd/rocket.png", "Make it a sunset scene with orange sky."),
    ("diffusers/sdxl_reference_input_cat.jpg", "Remove the cat and keep the background."),
    (
        "diffusers/controlnet-img2img.jpg",
        'Add the text "HELLO" written in bold white letters at the top.',
    ),
    ("diffusers/helios/wave.jpg", "Turn the water into lava."),
    ("diffusers/flux_ip_adapter_input.jpg", "Make everything look like it is made of clay."),
)
_SIZE = 1024
_STEPS = 40
_GUIDANCE = 4.0


def calibrate(model_dir: Path, edits: int, report: Path | None = None) -> None:
    """Record the projection input maxima over the edits and store the scales."""
    import torch
    from diffusers import JoyImageEditPipeline
    from huggingface_hub import hf_hub_download
    from PIL import Image

    from .dit import load_config

    pipe = JoyImageEditPipeline.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    key = scale_key(load_config(Path(model_dir) / "transformer"))
    names = projection_names(pipe.transformer.config.num_layers)
    maxima = dict.fromkeys(names, 0.0)
    modules = dict(pipe.transformer.named_modules())

    def hook(name):
        def record(_module, inputs):
            maxima[name] = max(maxima[name], float(inputs[0].detach().abs().amax()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    selected = CALIBRATION_EDITS[:edits]
    with torch.inference_mode():
        for index, (source, instruction) in enumerate(selected):
            path = hf_hub_download(IMAGE_REPO, source, repo_type="dataset", revision=IMAGE_REVISION)
            with Image.open(path) as image:
                pipe(
                    image=image.convert("RGB"),
                    prompt=instruction,
                    height=_SIZE,
                    width=_SIZE,
                    guidance_scale=_GUIDANCE,
                    num_inference_steps=_STEPS,
                    generator=torch.Generator(device="cpu").manual_seed(index),
                )
            print(f"calibrated edit {index + 1}/{len(selected)}", flush=True)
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
            json.dumps({"key": key, "edits": len(selected), "amax": maxima}, indent=1) + "\n"
        )


def main() -> None:
    """Parse the command line and run the calibration."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--edits", type=int, default=len(CALIBRATION_EDITS))
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    calibrate(args.model_dir, args.edits, args.report)


if __name__ == "__main__":
    main()
