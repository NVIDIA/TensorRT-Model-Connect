# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a ColUltraVBERT model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.colultravbert.calibrate_fp8_scales fetch --out <dir>
    python -m families.colultravbert.calibrate_fp8_scales calibrate \
        --model-dir <checkpoint> --data <dir>

``fetch`` stores the first 64 distinct pages, with one query each, of the
``vidore/infovqa_test_subsampled`` and ``vidore/arxivqa_test_subsampled`` test splits at
the revisions in ``DATASETS``. The quality study uses ``vidore/docvqa_test_subsampled``, so
calibration and evaluation data are disjoint. ``calibrate`` pads every page to a square
(the only document shape the runtime accepts), prepares it with the publisher processor,
runs the family's float32 export graphs over every page and query, records the largest
absolute input of each projection (the statistic of ModelOpt max calibration) and stores
``amax / 448`` under the model config key for the UltraBERT projections. A projection
whose scale is more than ``OUTLIER_RATIO`` times the median of its kind is stored as
``null`` and stays unquantized, as is every projection outside the recipe (the SigLIP
tower).
"""

import argparse
import io
import json
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

DATASETS = (
    ("vidore/infovqa_test_subsampled", "f793e830aaeae1ceb8a2df626fc555b3fd04d3db"),
    ("vidore/arxivqa_test_subsampled", "b8a106812c8682bab08935cf5d1b4566c82562de"),
)
PAGES_PER_DATASET = 64
QUERY_SUFFIX = "<end_of_utterance>" * 10


def kind(name):
    """Projection kind: the tower and the last two name components."""
    tower = "text:" if name.startswith("text_model.") else "vision:"
    return tower + ".".join(name.split(".")[-2:])


def in_recipe(name):
    """True for the projections the recipe quantizes: the UltraBERT layers."""
    return name.startswith("text_model.")


def scale_table(amax, names, quantized=in_recipe):
    """``amax / 448`` per projection; outliers and projections outside the recipe are ``None``."""
    missing = [name for name in names if quantized(name) and not amax.get(name)]
    if missing:
        raise RuntimeError(
            f"calibration saw no input for {len(missing)} projections: {missing[:3]}"
        )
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
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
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


def square(image):
    """Pad an RGB page with white to a square, top-left aligned."""
    from PIL import Image

    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, (0, 0))
    return canvas


def calibrate(model_dir, data):
    import torch
    from PIL import Image
    from sentence_transformers import MultiVectorEncoder
    from tokenizers import Tokenizer

    from . import graph
    from .model import document_prompt

    config = json.loads((model_dir / "config.json").read_text())
    model, projection = graph.load_checkpoint(model_dir, config)
    model, projection = model.cuda(), projection.cuda()
    names = projections(model)
    modules = dict(model.named_modules())
    amax = {}

    def record(name):
        def hook(_module, args):
            amax[name] = max(amax.get(name, 0.0), float(args[0].detach().abs().amax()))

        return hook

    for name in names:
        modules[name].register_forward_pre_hook(record(name))
    processor = MultiVectorEncoder(
        str(model_dir), trust_remote_code=True, device="cpu", local_files_only=True
    )
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    vision = graph.VisionGraph(model)
    embedding = graph.EmbeddingGraph(model.text_model, projection)
    document_ids = torch.tensor([tokenizer.encode(document_prompt()).ids], dtype=torch.int32)
    empty = torch.zeros((1, 1664, 768), device="cuda")
    with torch.inference_mode():
        for item in json.loads((data / "calibration.json").read_text()):
            image = square(Image.open(data / item["image"]).convert("RGB"))
            pixels = processor.preprocess([image], task="document")["pixel_values"][0]
            features = vision(pixels.float().cuda())
            embedding(document_ids.cuda(), features)
            query = tokenizer.encode(item["query"] + QUERY_SUFFIX).ids
            embedding(torch.tensor([query], dtype=torch.int32, device="cuda"), empty)
    table = scale_table(amax, names)
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text()) if path.exists() else {}
    stored[scale_key(config)] = table
    path.write_text(json.dumps(stored, indent=1, sort_keys=True) + "\n")
    outliers = sorted(name for name, value in table.items() if value is None and in_recipe(name))
    print(
        f"{scale_key(config)}: {sum(v is not None for v in table.values())} scales, outliers {outliers}"
    )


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
