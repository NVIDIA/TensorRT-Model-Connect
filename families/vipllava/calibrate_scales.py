# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the static FP8 activation scales of the VIP-LLaVA projector.

Not used when building a plan. Calibrate each supported checkpoint and commit
the updated ``fp8_activation_scales.json``::

    python -m families.vipllava.calibrate_scales --model-dir <checkpoint> --images <dir>

The original checkpoint runs in PyTorch (FP16) through
``VipLlavaModel.get_image_features`` on every image of the directory, fitted to
the 336 x 336 canvas with the checkpoint's CLIP processor. A forward pre-hook
records the largest absolute input of both projector linears (the statistic of
ModelOpt max calibration) and the file stores ``amax / 448``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTOR, scale_key


def calibrate(model_dir: Path, images: list[Path], out: Path | None = None) -> dict:
    """Return the stored entry (the scale of each projector linear)."""
    import torch
    from PIL import Image, ImageOps
    from transformers import CLIPImageProcessor, VipLlavaModel

    from .model import resolve

    cfg, _ = resolve(model_dir)
    processor = CLIPImageProcessor.from_pretrained(model_dir)
    model = VipLlavaModel.from_pretrained(model_dir, dtype=torch.float16).cuda().eval()
    amax = dict.fromkeys(PROJECTOR, 0.0)
    hooks = []
    for module_name, module in model.named_modules():
        if module_name in amax:

            def record(_module, args, key=module_name):
                amax[key] = max(amax[key], float(args[0].detach().abs().max()))

            hooks.append(module.register_forward_pre_hook(record))
    if len(hooks) != len(PROJECTOR):
        raise RuntimeError(f"hooked {len(hooks)} projector linears, expected {len(PROJECTOR)}")
    size = cfg["image_size"]
    with torch.no_grad():
        for path in images:
            with Image.open(path) as image:
                fitted = ImageOps.fit(image.convert("RGB"), (size, size), Image.Resampling.BICUBIC)
            pixels = processor(images=fitted, return_tensors="pt")["pixel_values"]
            model.get_image_features(pixel_values=pixels.cuda().half())
    for hook in hooks:
        hook.remove()
    missing = [name for name, value in amax.items() if not value > 0]
    if missing:
        raise RuntimeError(f"no calibrated activation amax for {missing[:4]}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    from safetensors import safe_open

    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    fingerprint = "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"
    with safe_open(str(model_dir / index[fingerprint]), framework="pt") as stream:
        weight = stream.get_tensor(fingerprint).float().numpy()
    key = scale_key(cfg, {fingerprint.removeprefix("vision_tower."): weight})
    entry = dict(sorted(scales.items()))
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[key] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="directory of .jpg images")
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    images = sorted(args.images.glob("*.jpg"))
    entry = calibrate(args.model_dir, images, args.out)
    print(f"wrote {len(entry)} scales to {args.out}")


if __name__ == "__main__":
    main()
