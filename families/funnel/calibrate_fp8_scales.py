# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of a Funnel Transformer checkpoint.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.funnel.calibrate_fp8_scales fetch --out texts
    python -m families.funnel.calibrate_fp8_scales calibrate \\
        --model-dir <original Funnel checkpoint> --texts texts

``fetch`` downloads the SST-2 ``train`` and ``validation`` splits (``stanfordnlp/sst2``)
and the WikiText-2 ``validation`` and ``test`` splits (``Salesforce/wikitext``, raw), both
at pinned revisions, and writes one JSON line per text (``text``, ``label``, ``split``).
``calibrate`` tokenizes the first ``--per-source`` SST-2 training sentences and WikiText-2
validation paragraphs, pads each to the default capacity (64 tokens, padding masked, as
the runtime does), runs them through the Transformers fp32 model with forward pre-hooks on
the quantized projections and stores ``max(abs(input)) / 448`` per projection (the
statistic of ModelOpt max calibration) under the checkpoint key (see
``quantization.scale_key``). The SST-2 validation and WikiText-2 test texts are left for
evaluation. A partial table is refused. ``fetch`` needs network access and ``pyarrow``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projections, scale_key

SOURCES = {
    "sst2": ("stanfordnlp/sst2", "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"),
    "wikitext": ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3"),
}
_FILES = {
    ("sst2", "train"): "data/train-00000-of-00001.parquet",
    ("sst2", "validation"): "data/validation-00000-of-00001.parquet",
    ("wikitext", "validation"): "wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    ("wikitext", "test"): "wikitext-2-raw-v1/test-00000-of-00001.parquet",
}
CAPACITY = 64
PER_SOURCE = 256


def fetch(out: Path) -> None:
    """Write the SST-2 sentences (with labels) and the WikiText-2 paragraphs as JSON lines."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    for (source, split), name in _FILES.items():
        repo, revision = SOURCES[source]
        local = hf_hub_download(repo, name, repo_type="dataset", revision=revision)
        rows = pq.read_table(local).to_pylist()
        if source == "sst2":
            items = [{"text": row["sentence"].strip(), "label": int(row["label"])} for row in rows]
        else:
            # Paragraphs only: skip blank lines and " = Heading = " lines.
            items = [
                {"text": row["text"].strip(), "label": None}
                for row in rows
                if len(row["text"].strip()) > 80 and not row["text"].strip().startswith("=")
            ]
        path = out / f"{source}_{split}.jsonl"
        path.write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
        print(f"wrote {len(items)} texts to {path}")


def load_texts(texts: Path, source: str, split: str, limit: int | None = None):
    """The texts and labels of one fetched split, in file order."""
    lines = (texts / f"{source}_{split}.jsonl").read_text(encoding="utf-8").splitlines()
    items = [json.loads(line) for line in lines[:limit]]
    return [item["text"] for item in items], [item["label"] for item in items]


def padded_batch(tokenizer, texts, capacity=CAPACITY, padding_id=0):
    """IDs and masks padded to ``capacity`` like the runtime (padding masked, truncated)."""
    ids, masks = [], []
    for text in texts:
        row = tokenizer(text, truncation=True, max_length=capacity)["input_ids"]
        ids.append(row + [padding_id] * (capacity - len(row)))
        masks.append([1] * len(row) + [0] * (capacity - len(row)))
    return ids, masks


def collect_amax(model, batches, names) -> dict[str, float]:
    """``max(abs(input))`` of the projections ``names`` over every ``(ids, mask)`` batch."""
    import torch

    modules = dict(model.named_modules())
    amax = dict.fromkeys(names, 0.0)

    def hook(name):
        def record(_module, inputs):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        return record

    handles = [modules[name].register_forward_pre_hook(hook(name)) for name in names]
    try:
        with torch.inference_mode():
            for ids, mask in batches:
                model(
                    input_ids=torch.tensor(ids, device=model.device),
                    attention_mask=torch.tensor(mask, device=model.device),
                )
    finally:
        for handle in handles:
            handle.remove()
    return amax


def calibrate(model_dir: Path, texts: Path, per_source: int) -> None:
    """Store the activation scales of the quantized projections under the checkpoint key."""
    import torch
    from transformers import AutoTokenizer, FunnelModel

    from .model import resolve

    cfg = resolve(model_dir)
    weights = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    key = scale_key(cfg, {name: value.float().numpy() for name, value in weights.items()})
    del weights
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = FunnelModel.from_pretrained(model_dir, dtype=torch.float32)
    model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    corpus = load_texts(texts, "sst2", "train", per_source)[0]
    corpus += load_texts(texts, "wikitext", "validation", per_source)[0]
    if not corpus:
        raise RuntimeError(f"no texts in {texts}; run the fetch command first")
    ids, masks = padded_batch(tokenizer, corpus, cfg["max_sequence_length"], cfg["pad_token_id"])
    batches = [(ids[i : i + 32], masks[i : i + 32]) for i in range(0, len(ids), 32)]
    names = projections(cfg)
    amax = collect_amax(model, batches, names)
    missing = sorted(name for name, value in amax.items() if not value > 0)
    if missing:
        raise RuntimeError(f"calibration saw no input for {len(missing)} projections: {missing}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: amax[name] / FP8_E4M3_MAX for name in names}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(amax)} scales from {len(corpus)} texts for {key!r} to {path}")


def main(argv=None) -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch")
    fetch_parser.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--texts", type=Path, required=True)
    run.add_argument("--per-source", type=int, default=PER_SOURCE)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.out)
    else:
        calibrate(args.model_dir, args.texts, args.per_source)


if __name__ == "__main__":
    main()
