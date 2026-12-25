# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for the EasyAnimate video denoiser.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.easyanimate.calibrate_fp8_scales --model-dir <EasyAnimate checkpoint>

The tool loads the Diffusers pipeline in PyTorch (BF16) with the family's checkpoint
adapter, puts a forward pre-hook on the quantized projections of every transformer block
(``quantization.PROJECTIONS``) and generates ``calibration_prompts()`` (32 prompts,
English and Chinese, the built profile of nine 256 x 256 frames, 50 guided steps, one seed
per prompt) while the hooks record ``max(abs(input))`` over the conditional and the
unconditional passes. It stores ``max / 448`` under the model config key (see
``quantization.scale_key``): one maximum over all prompts and steps. It needs a GPU and
``diffusers``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projection_names, scale_key

# 16 scenes x 2 styles = 32 calibration prompts; half of the scenes are Chinese.
_SCENES = (
    "A blacksmith hammers a glowing horseshoe in a dark workshop, sparks flying",
    "A woman in a yellow raincoat walks a dog along a wet cobblestone street",
    "A flock of flamingos takes off from a pink lagoon at sunrise",
    "A surfer rides a large blue wave, spray behind the board",
    "A freight train crosses a desert canyon at noon",
    "A tiger walks through tall grass in the early morning mist",
    "A dancer in a red dress spins on an empty stage under a spotlight",
    "A herd of wild horses gallops across a grassy plain",
    "一位老人在秋天的公园长椅上独自下棋",
    "雨后的梯田，农民戴着草帽在劳作",
    "夜晚的出租车驶过霓虹灯下湿漉漉的街道",
    "一只北极熊站在北极光下漂流的浮冰上",
    "陶艺师在旋转的转盘上塑造一个花瓶",
    "小河边的樱花树，花瓣随风飘落",
    "一艘帆船在暴风雨中航行，海浪拍打甲板",
    "孩子们在黄昏的尘土操场上踢足球",
)
_STYLES = (
    "photorealistic, natural light, high detail",
    "cinematic lighting, slow camera pan",
)
_SIZE = 256
_FRAMES = 9
_STEPS = 50
_GUIDANCE = 5.0


def calibration_prompts() -> list[str]:
    """The 32 calibration prompts (every scene in every style), in a fixed order."""
    return [f"{scene}, {style}" for style in _STYLES for scene in _SCENES]


def record_maxima(model_dir: Path, prompts: int, names: list[str]) -> dict[str, float]:
    """``max(abs(input))`` of every named transformer module over the calibration prompts."""
    import torch
    from diffusers import EasyAnimatePipeline

    from .checkpoint import load_transformer

    pipe = EasyAnimatePipeline.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        transformer=load_transformer(Path(model_dir) / "transformer", torch.bfloat16),
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    modules = dict(pipe.transformer.named_modules())
    maxima = dict.fromkeys(names, 0.0)

    def hook(name):
        def record(_module, inputs):
            maxima[name] = max(maxima[name], float(inputs[0].detach().abs().amax()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    texts = calibration_prompts()[:prompts]
    with torch.inference_mode():
        for index, text in enumerate(texts):
            pipe(
                text,
                num_frames=_FRAMES,
                height=_SIZE,
                width=_SIZE,
                num_inference_steps=_STEPS,
                guidance_scale=_GUIDANCE,
                negative_prompt="",
                generator=torch.Generator(device="cpu").manual_seed(index),
                output_type="latent",
            )
            print(f"calibrated prompt {index + 1}/{len(texts)}", flush=True)
    for handle in handles:
        handle.remove()
    return maxima


def calibrate(model_dir: Path, prompts: int, report: Path | None = None) -> None:
    """Record the projection input maxima over the prompts and store the scales."""
    config = json.loads((Path(model_dir) / "transformer" / "config.json").read_text())
    key = scale_key(argparse.Namespace(**config))
    maxima = record_maxima(model_dir, prompts, projection_names(config["num_layers"]))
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
            json.dumps({"key": key, "prompts": prompts, "amax": maxima}, indent=1) + "\n"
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
