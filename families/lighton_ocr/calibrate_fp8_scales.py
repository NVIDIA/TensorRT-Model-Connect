# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate LightOnOCR FP8 activation scales.

Not used when building an engine. Calibrate a model config once and commit the updated
``fp8_activation_scales.json``::

    python -m families.lighton_ocr.calibrate_fp8_scales fetch --out images
    python -m families.lighton_ocr.calibrate_fp8_scales calibrate --model-dir <checkpoint> --images images

``fetch`` writes OCRBench document pages (Doc-oriented VQA and Key Information
Extraction) and scene-text photos as PNG files; OCRBench's text-recognition crops are
left for evaluation. ``calibrate`` runs greedy OCR of
every image through the Transformers fp32 model with forward pre-hooks that record the
largest absolute input of each quantized decoder projection over the prompt and the
generated tokens, and stores ``max(abs(input)) / 448``. q, k and v read the same hidden
states and share one scale, as do gate and up. A projection whose range is more than
``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` (left unquantized):
one 8-bit scale cannot hold its outlier channel and the rest of its input. ``fetch`` needs network access;
``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
from pathlib import Path

from .config import Config
from .quantization import (
    ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, OUTLIER_RATIO, PROJECTIONS, projection_names, scale_key,
)

_DATASET = "echo840/OCRBench"
# Dataset revision the committed scales were calibrated with.
_DATASET_REVISION = "92a54bd1384387c178d5a07140a2d85e0a3d12e1"
_PARQUET = "data/test-00000-of-00001.parquet"
_PAGES = ("Doc-oriented VQA", "Key Information Extraction")
_SCENES = ("Scene Text-centric VQA",)
_PROJECTION = re.compile(r"language_model\.layers\.(?P<layer>\d+)\.(?P<module>self_attn\.(q|o)_proj|mlp\.(gate|down)_proj)$")
_SHARED = {
    "self_attn.q_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "self_attn.o_proj": ("self_attn.o_proj",),
    "mlp.gate_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "mlp.down_proj": ("mlp.down_proj",),
}


def scale_names(module_name: str) -> tuple[str, ...]:
    """Projections whose input a Transformers module reads, or () when it is not hooked."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return ()
    return tuple(f"layers.{match.group('layer')}.{name}" for name in _SHARED[match.group("module")])


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` times the median of its projection kind by None."""
    import statistics

    result = dict(scales)
    for stem in PROJECTIONS:
        kind = [value for name, value in scales.items() if name.endswith("." + stem)]
        if not kind:
            continue
        median = statistics.median(kind)
        for name, value in scales.items():
            if name.endswith("." + stem) and value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def fetch_images(out: Path, pages: int, scenes: int, skip_pages: int) -> None:
    """Write ``pages`` document pages (after skipping ``skip_pages`` in a fixed shuffle) and ``scenes`` photos."""
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    rows = parquet.read_table(hf_hub_download(_DATASET, _PARQUET, repo_type="dataset",
                                              revision=_DATASET_REVISION)).to_pylist()
    page_rows = [index for index, row in enumerate(rows) if row["question_type"] in _PAGES]
    scene_rows = [index for index, row in enumerate(rows) if row["question_type"] in _SCENES]
    random.Random(0).shuffle(page_rows)
    random.Random(1).shuffle(scene_rows)
    chosen = page_rows[skip_pages:skip_pages + pages] + scene_rows[:scenes]
    for index in chosen:
        image = rows[index]["image"]
        data = image["bytes"] if isinstance(image, dict) else image
        Image.open(io.BytesIO(data)).convert("RGB").save(out / f"{index:04d}.png")
    print(f"wrote {len(chosen)} images to {out}")


def calibrate(model_dir: Path, images: Path, max_new_tokens: int) -> None:
    """Record the input range of every quantized projection over greedy OCR; store the scales."""
    import torch
    from PIL import Image
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

    config = Config.from_dir(model_dir)
    processor = LightOnOcrProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    model = LightOnOcrForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, local_files_only=True).cuda().eval()
    files = sorted(images.glob("*.png"))
    if not files:
        raise RuntimeError(f"no png images in {images}")
    amax: dict[str, float] = {}

    def make_hook(names: tuple[str, ...]):
        def hook(_module, inputs):
            value = float(inputs[0].detach().abs().max())
            for name in names:
                amax[name] = max(amax.get(name, 0.0), value)

        return hook

    for name, module in model.named_modules():
        names = scale_names(name)
        if names:
            module.register_forward_pre_hook(make_hook(names))
    with torch.inference_mode():
        for path in files:
            image = Image.open(path).convert("RGB")
            if min(image.size) < 15:
                continue
            inputs = processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "image", "image": image}]}],
                add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
            model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    scales = {name: amax[name] / FP8_E4M3_MAX for name in projection_names(config) if amax.get(name, 0) > 0}
    if set(scales) != set(projection_names(config)):
        raise RuntimeError(
            f"calibrated {len(scales)} of {len(projection_names(config))} projections; refusing a partial table"
        )
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    scales = drop_outliers(scales)
    table[scale_key(config)] = {name: scales[name] for name in projection_names(config)}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    skipped = sorted(name for name, value in scales.items() if value is None)
    print(f"wrote {len(scales)} scales for {scale_key(config)!r} to {path}; unquantized outliers: {skipped}")


def main(argv=None) -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--pages", type=int, default=64)
    fetch.add_argument("--scenes", type=int, default=32)
    fetch.add_argument("--skip-pages", type=int, default=24)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--images", type=Path, required=True)
    run.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch_images(args.out, args.pages, args.scenes, args.skip_pages)
    else:
        calibrate(args.model_dir, args.images, args.max_new_tokens)


if __name__ == "__main__":
    main()
