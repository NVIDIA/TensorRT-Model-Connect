# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a BridgeTower model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.bridgetower.calibrate_fp8_scales fetch --out pairs
    python -m families.bridgetower.calibrate_fp8_scales calibrate \
        --model-dir <original BridgeTower checkpoint> --pairs pairs

``fetch`` writes the first ``--count`` COCO 2017 validation images that have Karpathy-split
captions (ungated datasets ``detection-datasets/coco`` and ``yerevann/coco-karpathy``) as
``<image id>.jpg`` plus ``captions.json`` (image id -> captions, in dataset order).
``calibrate`` loads the model in PyTorch (fp32) and runs ``BridgeTowerForImageAndTextRetrieval``
on each of the first ``--calib-images`` images with its first caption, the second caption of
another image (a non-matching pair), and, for every fourth image, all its captions joined
(a long query), and, for every eighth image, the captions of the following images joined and
cut at 512 tokens (a maximum-length query). Forward hooks record ``max(abs(input))`` of every quantized projection
(the statistic of ModelOpt max calibration; ModelOpt cannot see the input of the image
tower's ``out_proj``, which ``nn.MultiheadAttention`` calls as a functional, so the hook
recomputes it). The tool stores ``amax / 448`` under the model config key (see
``quantization.scale_key``). A projection whose scale is above 20 times the median of its
kind is stored as ``null`` and stays in the work precision. The images after the first
``--calib-images`` are left for evaluation. ``fetch`` needs network access; ``calibrate``
needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    CROSS_PREFIXES,
    CROSS_PROJECTIONS,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    TEXT_PREFIX,
    TEXT_PROJECTIONS,
    VISION_PREFIX,
    VISION_PROJECTIONS,
    projections,
    scale_key,
)

_IMAGES = "detection-datasets/coco"
_CAPTIONS = "yerevann/coco-karpathy"
MAX_TEXT_TOKENS = 512
_KINDS = (
    (VISION_PREFIX, VISION_PROJECTIONS),
    (TEXT_PREFIX, TEXT_PROJECTIONS),
    *((prefix, CROSS_PROJECTIONS) for prefix in CROSS_PREFIXES),
)
_PROJECTION_NAME = re.compile(
    "^(?:"
    + "|".join(
        rf"{re.escape(prefix)}\.\d+\.(?:{'|'.join(re.escape(stem) for stem in stems)})"
        for prefix, stems in _KINDS
    )
    + ")$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantizable projection."""
    name = module_name.removeprefix("bridgetower.")
    return name if _PROJECTION_NAME.match(name) else None


def fetch_pairs(out: Path, count: int) -> None:
    """Write the first ``count`` COCO validation images that have captions, and the captions."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    captions: dict[int, list[str]] = {}
    for split in ("validation", "test"):
        path = hf_hub_download(
            _CAPTIONS, f"data/{split}-00000-of-00001.parquet", repo_type="dataset"
        )
        for row in pq.read_table(path, columns=["cocoid", "sentences"]).to_pylist():
            captions[int(row["cocoid"])] = list(row["sentences"])
    files = sorted(
        name
        for name in HfApi().list_repo_files(_IMAGES, repo_type="dataset")
        if name.startswith("data/val") and name.endswith(".parquet")
    )
    chosen: dict[str, list[str]] = {}
    for name in files:
        path = hf_hub_download(_IMAGES, name, repo_type="dataset")
        for row in pq.read_table(path, columns=["image_id", "image"]).to_pylist():
            image_id = int(row["image_id"])
            if image_id in captions and len(chosen) < count:
                (out / f"{image_id}.jpg").write_bytes(row["image"]["bytes"])
                chosen[str(image_id)] = captions[image_id]
        if len(chosen) >= count:
            break
    (out / "captions.json").write_text(json.dumps(chosen, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(chosen)} images and captions to {out}")


def calibration_texts(captions: list[list[str]], index: int) -> list[str]:
    """The queries of calibration image ``index``: own caption, a non-matching one, long."""
    texts = [captions[index][0], captions[(index + 7) % len(captions)][1]]
    if index % 4 == 0:
        texts.append(" ".join(captions[index]))
    if index % 8 == 0:
        # A maximum-length query: the captions of the next images, cut at 512 tokens.
        following = [captions[(index + step) % len(captions)] for step in range(40)]
        texts.append(" ".join(" ".join(group) for group in following))
    return texts


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace scales above ``OUTLIER_RATIO`` x the median of their kind by None."""
    result: dict[str, float | None] = dict(scales)
    for prefix, stems in _KINDS:
        for stem in stems:
            kind = {
                name: value
                for name, value in scales.items()
                if name.startswith(f"{prefix}.") and name.endswith(f".{stem}")
            }
            if not kind:
                continue
            median = statistics.median(kind.values())
            for name, value in kind.items():
                if value > OUTLIER_RATIO * median:
                    result[name] = None
    return result


def _record_hooks(model, amax: dict[str, float]):
    """Register hooks that keep the running ``max(abs(input))`` of every quantized projection."""
    import torch
    import torch.nn.functional as functional

    def update(name: str, tensor) -> None:
        amax[name] = max(amax.get(name, 0.0), float(tensor.detach().abs().max()))

    hooks = []
    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.MultiheadAttention):
            in_proj = projection_name(f"{module_name}.in_proj")
            out_proj = projection_name(f"{module_name}.out_proj")
            if in_proj is None or out_proj is None:
                continue

            def attention_hook(mod, args, kwargs, output, in_proj=in_proj, out_proj=out_proj):
                # Recompute the attention context: the out_proj input is not a module input.
                x = args[0]
                update(in_proj, x)
                length, batch, width = x.shape
                heads = mod.num_heads
                q, k, v = functional.linear(x, mod.in_proj_weight, mod.in_proj_bias).chunk(3, -1)

                def split(t):
                    return t.reshape(length, batch * heads, width // heads).transpose(0, 1)

                scores = split(q) @ split(k).transpose(1, 2) / (width // heads) ** 0.5
                context = torch.softmax(scores, -1) @ split(v)
                update(out_proj, context.transpose(0, 1).reshape(length, batch, width))

            hooks.append(module.register_forward_hook(attention_hook, with_kwargs=True))
        elif isinstance(module, torch.nn.Linear):
            name = projection_name(module_name)
            if name is None:
                continue

            def linear_hook(mod, args, output, name=name):
                update(name, args[0])

            hooks.append(module.register_forward_hook(linear_hook))
    return hooks


def calibrate(model_dir: Path, pairs: Path, calib_images: int) -> None:
    """Run max calibration and store the activation scales under the model config key."""
    import torch
    from PIL import Image
    from transformers import (
        AutoTokenizer,
        BridgeTowerForImageAndTextRetrieval,
        BridgeTowerImageProcessor,
        BridgeTowerProcessor,
    )

    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    key = scale_key(cfg)
    table_captions = json.loads((pairs / "captions.json").read_text(encoding="utf-8"))
    ids = list(table_captions)[:calib_images]
    if not ids:
        raise RuntimeError(f"no pairs in {pairs}; run the fetch command first")
    captions = [table_captions[image_id] for image_id in ids]
    processor = BridgeTowerProcessor(
        image_processor=BridgeTowerImageProcessor.from_pretrained(str(model_dir)),
        tokenizer=AutoTokenizer.from_pretrained(str(model_dir)),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = (
        BridgeTowerForImageAndTextRetrieval.from_pretrained(
            str(model_dir), attn_implementation="eager"
        )
        .to("cuda", torch.float32)
        .eval()
    )
    amax: dict[str, float] = {}
    hooks = _record_hooks(model, amax)
    with torch.no_grad():
        for index, image_id in enumerate(ids):
            image = Image.open(pairs / f"{image_id}.jpg").convert("RGB")
            for text in calibration_texts(captions, index):
                batch = processor(
                    image, text, return_tensors="pt", truncation=True, max_length=MAX_TEXT_TOKENS
                )
                model(**{name: value.cuda() for name, value in batch.items()})
    for hook in hooks:
        hook.remove()

    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(
            f"calibration missed {len(expected - set(scales))} projections "
            f"(first: {sorted(expected - set(scales))[:3]})"
        )
    table_scales = mark_outliers(scales)
    outliers = sorted(name for name, value in table_scales.items() if value is None)
    print(f"outlier projections stored as null ({len(outliers)}): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(table_scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table_scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=228)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--pairs", type=Path, required=True)
    run.add_argument("--calib-images", type=int, default=128)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_pairs(args.out, args.count)
    else:
        calibrate(args.model_dir, args.pairs, args.calib_images)


if __name__ == "__main__":
    main()
