# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a UDOP checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.udop.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Transformers ``UdopForConditionalGeneration`` over the calibration
documents (encoder) and its own greedy outputs (decoder, up to 32 tokens) and records
``max(abs(input)) / 448`` of every quantized projection with forward pre-hooks (the statistic of
ModelOpt ``FP8_DEFAULT_CFG`` max calibration).

Calibration documents: 48 rendered pages with their word boxes. 32 pages hold 40 to 300
words of articles from the ``cnn_dailymail`` 3.0.0 train split (pinned dataset revision) and
16 pages hold short labeled forms; the prompts ask questions, a summary or a document class.

A projection whose scale is more than 20 times the median of the same projection in the
other layers has a massive activation: it is stored as ``null`` and stays bf16.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projections, scale_key

CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
CNN_FILE = "3.0.0/train-00000-of-00003.parquet"
ARTICLES = 32
FORMS = 16
TARGET_TOKENS = 32
OUTLIER_RATIO = 20.0
PAGE = (768, 1024)
ARTICLE_PROMPTS = (
    "Question answering. What is the title?",
    "Question answering. Who is mentioned first?",
    "Summarize the document.",
    "Document classification.",
)
FORM_FIELDS = (
    ("Invoice", "What is the invoice number?", ("A1043", "77812", "N-2209")),
    ("Total", "What is the total?", ("$41.20", "$1,290.00", "$7.05")),
    ("Date", "What is the date?", ("03/14/2024", "June 2, 1998", "11-30-2019")),
    ("From", "Who is the sender?", ("Dana Ortiz", "R. Patel", "Acme Supply Co.")),
    ("City", "Which city is listed?", ("Lisbon", "Osaka", "Calgary")),
    ("Status", "What is the status?", ("Paid", "Pending review", "Shipped")),
)


def _render(lines: list[list[str]], size: tuple[int, int], font_size: int):
    """Draw ``lines`` of words on a white page; return the image and ``[word, box]`` entries
    with boxes normalized to [0, 1000]."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=font_size)
    entries, y = [], 24
    for line in lines:
        x = 24
        for word in line:
            box = draw.textbbox((x, y), word, font=font)
            if box[2] > size[0] - 24:
                x, y = 24, y + font_size + 8
                box = draw.textbbox((x, y), word, font=font)
            if box[3] > size[1] - 24:
                return image, entries
            draw.text((x, y), word, font=font, fill="black")
            entries.append(
                [
                    word,
                    [
                        box[0] * 1000 // size[0],
                        box[1] * 1000 // size[1],
                        box[2] * 1000 // size[0],
                        box[3] * 1000 // size[1],
                    ],
                ]
            )
            x = box[2] + font_size // 2
        y += font_size + 14
    return image, entries


def calibration_documents() -> list[tuple[object, str, list]]:
    """(image, prompt, entries) of every calibration document."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    articles = pq.read_table(path, columns=["article"]).column(0).to_pylist()[:ARTICLES]
    rng = random.Random(0)
    documents = []
    for index, article in enumerate(articles):
        words = str(article).split()[: 40 + (index * 260) // (ARTICLES - 1)]
        lines = [words[start : start + 12] for start in range(0, len(words), 12)]
        image, entries = _render(lines, PAGE, 18)
        documents.append((image, ARTICLE_PROMPTS[index % len(ARTICLE_PROMPTS)], entries))
    for index in range(FORMS):
        fields = rng.sample(FORM_FIELDS, 4)
        lines = [[f"{label}:", *rng.choice(values).split()] for label, _, values in fields]
        image, entries = _render(lines, (640, 480), 24)
        documents.append((image, f"Question answering. {fields[index % 4][1]}", entries))
    return documents


def _kind(name: str) -> str:
    """Projection kind: the stack and the projection (``decoder.layer.2.DenseReluDense.wo``)."""
    parts = name.split(".")
    return ".".join([parts[0], *parts[3:]])


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off the projections whose scale is above 20 times the median of their kind."""
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_kind(name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > OUTLIER_RATIO * median[_kind(name)]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def calibrate(model_dir: Path) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import AutoProcessor, UdopForConditionalGeneration

    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    key = scale_key(config)
    names = projections(config["num_layers"])
    processor = AutoProcessor.from_pretrained(model_dir, apply_ocr=False, use_fast=False)
    model = UdopForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32)
    model = model.float().cuda().eval()
    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].detach().abs().max())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    wanted = set(names)
    for module_name, module in model.named_modules():
        if module_name in wanted and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(module_name))
    with torch.inference_mode():
        for image, prompt, entries in calibration_documents():
            words, boxes = zip(*entries)
            encoding = processor(
                image,
                prompt,
                text_pair=list(words),
                boxes=list(boxes),
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to("cuda")
            # Greedy decoding runs the decoder on its own outputs, one token at a time.
            model.generate(
                **encoding,
                max_new_tokens=TARGET_TOKENS,
                do_sample=False,
                num_beams=1,
                use_cache=False,
            )
    if sorted(amax) != sorted(names) or not all(value > 0 for value in amax.values()):
        missing = sorted(set(names) - set(amax))
        raise RuntimeError(f"calibrated {len(amax)} of {len(names)} projections ({missing[:3]})")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in bf16: input scale {scales[name]:.4g} is a massive activation")
    entries = {**kept, **dict.fromkeys(excluded)}
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: entries[name] for name in names}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} bf16 entries for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    calibrate(parser.parse_args(argv).model_dir)


if __name__ == "__main__":
    main()
