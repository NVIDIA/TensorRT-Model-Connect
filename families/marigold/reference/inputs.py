# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-latent appearance-map cases from the Marigold family manifest."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

OUTPUTS = ("albedo", "roughness", "metallicity")


def _png_file(image: Image.Image) -> dict[str, dict[str, str]]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return {"$file": {"suffix": ".png", "b64": base64.b64encode(buffer.getvalue()).decode()}}


def _latent_file(seed: int, height: int, width: int) -> dict[str, dict[str, str]]:
    noise = np.random.default_rng(seed).standard_normal((1, 8, height // 8, width // 8), dtype=np.float32)
    return {"$file": {"suffix": ".f32", "b64": base64.b64encode(noise.astype("<f4").tobytes()).decode()}}


def records(count: int) -> list[dict]:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "tests/manifests/marigold-iid-appearance-v1-1.json").read_text(encoding="utf-8"))
    case = manifest["testcases"][0]
    height, width = int(manifest["image_height"]), int(manifest["image_width"])
    steps, base_seed = int(case["num_steps"]), int(case["seed"])
    with Image.open(root / "tests" / case["image"]) as source:
        resized = source.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    variants = [
        ("orig", resized, base_seed),
        ("flip", resized.transpose(Image.Transpose.FLIP_LEFT_RIGHT), base_seed + 4),
    ]
    result = []
    for tag, image, seed in variants:
        image_file = _png_file(image)
        latent_file = _latent_file(seed, height, width)
        for output in OUTPUTS:
            result.append({
                "id": f"{tag}-seed{seed}-{output}",
                "cluster": Path(case["image"]).stem,
                "request": {
                    "prompt": "",
                    "image_path": image_file,
                    "initial_latents_path": latent_file,
                    "num_steps": steps,
                    "output": output,
                },
            })
            if len(result) >= count:
                return result
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(records(parser.parse_args().count)))
