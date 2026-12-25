# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of ``quantization.py``.

Runs the original checkpoint in Transformers (FP32, eager attention, TF32 off) with the family's prompt and greedy
generation (up to 256 new tokens) and records max(|input|) of every decoder projection with forward pre-hooks (the
statistic of ModelOpt's FP8 max calibration). The scale is that maximum divided by 448. GOT-OCR 2.0 is calibrated on
64 OCRBench document pages, PP-Chart2Table on 40 ChartQA test charts; the first shuffled pages and charts are held
out for evaluation and skipped here. Needs ``pyarrow``.

    python -m families.got_ocr2.calibrate_scales --model-dir <checkpoint snapshot>
"""

import argparse
import io
import json
import random
import re
from pathlib import Path

OCRBENCH = (
    "echo840/OCRBench",
    "92a54bd1384387c178d5a07140a2d85e0a3d12e1",
    "data/test-00000-of-00001.parquet",
)
CHARTQA = (
    "HuggingFaceM4/ChartQA",
    "b605b6e08b57faf4359aeb2fe6a3ca595f99b6c5",
    "data/test-00000-of-00001-e2cd0b7a0f9eb20d.parquet",
)
DOCUMENT_TYPES = ("Doc-oriented VQA", "Key Information Extraction")
HELD_OUT = {"got_ocr2": 24, "pp_chart2table": 16}
COUNT = {"got_ocr2": 64, "pp_chart2table": 40}
NEW_TOKENS = 256
_PROJECTION = re.compile(r"model\.language_model\.(layers\.\d+\.(self_attn|mlp)\.\w+_proj)")


def projection_name(module_name):
    """The quantization name of a Transformers module, or None for modules outside the decoder layers."""
    match = _PROJECTION.fullmatch(module_name)
    return None if match is None else "language_model.model." + match.group(1)


def select(items, held_out, count, seed=0):
    """The calibration slice after the shuffled held-out evaluation items."""
    items = list(items)
    random.Random(seed).shuffle(items)
    return items[held_out : held_out + count]


def _images(model_type):
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download
    from PIL import Image

    repo, revision, filename = OCRBENCH if model_type == "got_ocr2" else CHARTQA
    table = parquet.read_table(
        hf_hub_download(repo, filename, repo_type="dataset", revision=revision)
    )
    if model_type == "got_ocr2":
        rows = table.to_pylist()
        chosen = [
            rows[index]["image"]
            for index in select(
                [index for index, row in enumerate(rows) if row["question_type"] in DOCUMENT_TYPES],
                HELD_OUT[model_type],
                COUNT[model_type],
            )
        ]
    else:
        rows = table.select(["image"]).to_pylist()
        unique, seen = [], set()
        for index in select(range(len(rows)), 0, len(rows)):
            data = rows[index]["image"]["bytes"]
            if data not in seen:
                seen.add(data)
                unique.append(rows[index]["image"])
        chosen = unique[HELD_OUT[model_type] : HELD_OUT[model_type] + COUNT[model_type]]
    return [
        Image.open(io.BytesIO(image["bytes"] if isinstance(image, dict) else image)).convert("RGB")
        for image in chosen
    ]


def calibrate(model_dir, model_type):
    import torch
    from transformers import GotOcr2Config, GotOcr2ForConditionalGeneration

    from .tests.reference import prepare, without_tf32

    chart = model_type != "got_ocr2"
    options = {}
    if chart:
        metadata = json.loads((model_dir / "config.json").read_text())
        metadata.pop("model_type")
        options["config"] = GotOcr2Config(**metadata)
    maxima, hooks = {}, []
    with without_tf32():
        model = (
            GotOcr2ForConditionalGeneration.from_pretrained(
                model_dir, dtype=torch.float32, attn_implementation="eager", **options
            )
            .cuda()
            .eval()
        )
        for module_name, module in model.named_modules():
            name = projection_name(module_name)
            if name is not None and isinstance(module, torch.nn.Linear):

                def record(_, inputs, name=name):
                    maxima[name] = max(
                        maxima.get(name, 0.0), inputs[0].detach().abs().amax().item()
                    )

                hooks.append(module.register_forward_pre_hook(record))
        for image in _images(model_type):
            path = Path(model_dir).parent / ".calibration.png"
            image.save(path)
            processor, batch = prepare(Path(model_dir), path, chart=chart)
            path.unlink()
            generation = (
                {} if chart else {"tokenizer": processor.tokenizer, "stop_strings": "<|im_end|>"}
            )
            with torch.inference_mode():
                model.generate(
                    **batch.to("cuda"), do_sample=False, max_new_tokens=NEW_TOKENS, **generation
                )
    for hook in hooks:
        hook.remove()
    return maxima


def main(argv=None):
    import numpy as np

    from .checkpoint import LANGUAGE, load_weights
    from .config import model_config, read_config
    from .quantization import FP8_MAX, SCALES_PATH, fingerprint, identity, projection_names

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=SCALES_PATH)
    args = parser.parse_args(argv)
    model_type = model_config(read_config(args.model_dir / "config.json"))["model_type"]
    maxima = calibrate(args.model_dir, model_type)
    names = projection_names()
    if not set(names) <= set(maxima) or not all(
        np.isfinite(maxima[name]) and maxima[name] > 0 for name in names
    ):
        raise RuntimeError("calibration did not record a positive maximum for every projection")
    weights = load_weights(args.model_dir / "model.safetensors", (LANGUAGE + "norm",), model_type)
    table = json.loads(args.output.read_text()) if args.output.exists() else {}
    table[fingerprint(model_type)] = {
        "identity": identity(weights),
        "calibration": {
            "images": COUNT[model_type],
            "new_tokens": NEW_TOKENS,
            "source": list(OCRBENCH if model_type == "got_ocr2" else CHARTQA),
        },
        "scales": {name: maxima[name] / FP8_MAX for name in names},
    }
    args.output.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
