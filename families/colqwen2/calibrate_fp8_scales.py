# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate FP8 activation scales for a ColQwen2 model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.colqwen2.calibrate_fp8_scales fetch --out <dir>
    python -m families.colqwen2.calibrate_fp8_scales calibrate --model-dir <checkpoint> --data <dir>

``fetch`` stores the first 64 distinct pages, with one query each, of the
``vidore/infovqa_test_subsampled`` and ``vidore/arxivqa_test_subsampled`` test splits at
the revisions in ``DATASETS``. The family's quality study uses ``vidore/docvqa_test_subsampled``,
so calibration and evaluation data are disjoint. ``calibrate`` runs the original float32
model over every page (resized to the 224x224 profile) and every query, records the largest
absolute input of each projection (the statistic of ModelOpt max calibration) and stores
``amax / 448`` under the model config key. A projection whose scale is more than
``OUTLIER_RATIO`` times the median of its kind is stored as ``null`` and stays unquantized,
as is every projection outside the recipe (the vision tower).
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    TEXT_PREFIX,
    projections,
    scale_key,
)

DATASETS = (
    ("vidore/infovqa_test_subsampled", "f793e830aaeae1ceb8a2df626fc555b3fd04d3db"),
    ("vidore/arxivqa_test_subsampled", "b8a106812c8682bab08935cf5d1b4566c82562de"),
)
PAGES_PER_DATASET = 64
IMAGE_SIZE = 224


def checkpoint_name(module_name: str) -> str:
    """Checkpoint name of an HF module path (``vlm.model.`` becomes ``vlm.``)."""
    return module_name.replace("vlm.model.", "vlm.", 1)


def kind(name: str) -> str:
    """Projection kind: the tower and the last two name components."""
    tower = "text" if name.startswith(TEXT_PREFIX) else "vision"
    return tower + ":" + ".".join(name.split(".")[-2:])


def scale_table(amax: dict[str, float], names: list[str], quantized) -> dict[str, float | None]:
    """``amax / 448`` per projection; outliers and projections outside the recipe are ``None``."""
    missing = [name for name in names if quantized(name) and not amax.get(name)]
    if missing:
        raise RuntimeError(
            f"calibration saw no input for {len(missing)} projections: {missing[:3]}"
        )
    table = {name: amax[name] / FP8_E4M3_MAX if quantized(name) else None for name in names}
    groups: dict[str, list[str]] = {}
    for name in names:
        if table[name] is not None:
            groups.setdefault(kind(name), []).append(name)
    for members in groups.values():
        median = statistics.median(table[name] for name in members)
        for name in members:
            if table[name] > OUTLIER_RATIO * median:
                table[name] = None
    return table


def fetch(out: Path) -> None:
    from huggingface_hub import hf_hub_download, HfApi
    import pyarrow.parquet as pq
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    items = []
    for repo, revision in DATASETS:
        files = sorted(
            f.rfilename
            for f in HfApi().dataset_info(repo, revision=revision).siblings
            if f.rfilename.endswith(".parquet")
        )
        seen, taken = set(), 0
        for file in files:
            path = hf_hub_download(repo, file, repo_type="dataset", revision=revision)
            for row in pq.read_table(path, columns=["query", "image"]).to_pylist():
                data = row["image"]["bytes"]
                if not row["query"] or data in seen:
                    continue
                seen.add(data)
                name = f"{repo.split('/')[1]}_{taken:04d}.png"
                Image.open(io.BytesIO(data)).convert("RGB").save(out / name)
                items.append({"image": name, "query": row["query"]})
                taken += 1
                if taken == PAGES_PER_DATASET:
                    break
            if taken == PAGES_PER_DATASET:
                break
    (out / "calibration.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))


def calibrate(model_dir: Path, data: Path) -> None:
    import torch
    from PIL import Image
    from transformers import ColQwen2ForRetrieval, ColQwen2Processor

    processor = ColQwen2Processor.from_pretrained(model_dir, local_files_only=True)
    model = ColQwen2ForRetrieval.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", local_files_only=True
    )
    model = model.cuda().eval()
    config = model.config.to_dict()
    amax: dict[str, float] = {}

    def record(name):
        def hook(_module, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].detach().abs().amax()))

        return hook

    for module_name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(record(checkpoint_name(module_name)))
    items = json.loads((data / "calibration.json").read_text())
    with torch.inference_mode():
        for item in items:
            image = Image.open(data / item["image"]).convert("RGB")
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
            for inputs in (
                processor(text=[item["query"]], return_tensors="pt"),
                processor(images=[image], return_tensors="pt"),
            ):
                if inputs.input_ids.shape[1] <= 128:
                    model(**inputs.to("cuda"), use_cache=False)
    table = scale_table(amax, projections(config), lambda name: name.startswith(TEXT_PREFIX))
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text()) if path.exists() else {}
    stored[scale_key(config)] = table
    path.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    skipped = sorted(
        name for name, value in table.items() if value is None and name.startswith(TEXT_PREFIX)
    )
    print(
        f"{scale_key(config)}: {sum(v is not None for v in table.values())} scales, outliers {skipped}"
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch").add_argument("--out", type=Path, required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--data", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.out)
    else:
        calibrate(args.model_dir, args.data)


if __name__ == "__main__":
    main()
