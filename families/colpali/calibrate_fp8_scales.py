# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a ColPali model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.colpali.calibrate_fp8_scales fetch --out <dir>
    python -m families.colpali.calibrate_fp8_scales calibrate --model-dir <checkpoint> --data <dir>

``fetch`` stores the first 64 distinct pages, with one query each, of the
``vidore/infovqa_test_subsampled`` and ``vidore/arxivqa_test_subsampled`` test splits at
the revisions in ``DATASETS``. The family's quality study uses ``vidore/docvqa_test_subsampled``,
so calibration and evaluation data are disjoint. ``calibrate`` runs the original float32
model over every page (448x448, as the official processor prepares it) and every query,
records the largest absolute input of each projection (the statistic of ModelOpt max
calibration) and stores ``amax / 448`` under the model config key. A projection whose
scale is more than ``OUTLIER_RATIO`` times the median of its kind is stored as ``null``
and stays unquantized, as is every projection outside the recipe (the SigLIP tower).
"""
import argparse
import io
import json
import statistics
from pathlib import Path

from .quantization import (ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, OUTLIER_RATIO, TEXT_PREFIX,
    projections, scale_key)

DATASETS = (
    ("vidore/infovqa_test_subsampled", "f793e830aaeae1ceb8a2df626fc555b3fd04d3db"),
    ("vidore/arxivqa_test_subsampled", "b8a106812c8682bab08935cf5d1b4566c82562de"),
)
PAGES_PER_DATASET = 64


def kind(name):
    """Projection kind: the tower and the last two name components."""
    return ("text:" if name.startswith(TEXT_PREFIX) else "vision:") + ".".join(name.split(".")[-2:])


def scale_table(amax, names, quantized):
    """``amax / 448`` per projection; outliers and projections outside the recipe are ``None``."""
    missing = [name for name in names if quantized(name) and not amax.get(name)]
    if missing:
        raise RuntimeError(f"calibration saw no input for {len(missing)} projections: {missing[:3]}")
    table = {name: amax[name] / FP8_E4M3_MAX if quantized(name) else None for name in names}
    groups = {}
    for name in names:
        if table[name] is not None:
            groups.setdefault(kind(name), []).append(name)
    for members in groups.values():
        median = statistics.median(table[name] for name in members)
        for name in members:
            if table[name] > OUTLIER_RATIO * median:
                table[name] = None
    return table


def fetch(out):
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for repo, revision in DATASETS:
        files = sorted(f.rfilename for f in HfApi().dataset_info(repo, revision=revision).siblings
            if f.rfilename.endswith(".parquet"))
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


def calibrate(model_dir, data):
    import torch
    from PIL import Image
    from transformers import ColPaliForRetrieval, ColPaliProcessor
    processor = ColPaliProcessor.from_pretrained(model_dir, local_files_only=True)
    processor.query_prefix = "Query: "
    model = ColPaliForRetrieval.from_pretrained(model_dir, local_files_only=True,
        dtype=torch.float32, attn_implementation="eager").cuda().eval()
    amax = {}

    def record(name):
        def hook(_module, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].detach().abs().amax()))
        return hook

    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(record(name))
    with torch.inference_mode():
        for item in json.loads((data / "calibration.json").read_text()):
            image = Image.open(data / item["image"]).convert("RGB")
            for inputs in (processor.process_queries(item["query"], return_tensors="pt"),
                    processor.process_images(image, return_tensors="pt")):
                model(**inputs.to("cuda"), use_cache=False)
    table = scale_table(amax, projections(model.config), lambda name: name.startswith(TEXT_PREFIX))
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text()) if path.exists() else {}
    stored[scale_key(model.config)] = table
    path.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    outliers = sorted(n for n, v in table.items() if v is None and n.startswith(TEXT_PREFIX))
    print(f"{scale_key(model.config)}: {sum(v is not None for v in table.values())} scales, "
        f"outliers {outliers}")


def main(argv=None):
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
