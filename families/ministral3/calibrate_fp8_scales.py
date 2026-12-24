# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a Ministral 3 encoder.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.ministral3.calibrate_fp8_scales --model-dir <original BF16 checkpoint>

The tool loads the checkpoint with Hugging Face ``AutoModel`` in BF16, runs ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) over the calibration text and stores
``input_quantizer.amax / 448`` of every quantized projection under the model-config key
(``quantization.scale_key``).

Calibration text (pinned dataset revision): the first 256 articles of the ``cnn_dailymail``
3.0.0 train split with the document prompt, up to 512 tokens each, their highlights with the
query prompt, and 8 sequences of 4096 tokens and 2 of 16384 tokens cut from the next 400
articles, so the static scales also cover long inputs. The text is disjoint from the
WikiText-2 test paragraphs used to measure the quality.

A projection whose scale is more than 20 times the median of the same projection in the other
layers has a massive activation: it is stored as ``null`` and its GEMM stays BF16.

Then the FP8 GEMMs are ranked by how much the embeddings move: the BF16 model with every FP8
GEMM simulated (per-row FP8 weights, static FP8 inputs, as in the engine) is compared with the
float32 model on a development split (articles 800 to 863 of the same file and their
highlights, disjoint from the calibration text), once with each GEMM left BF16. The
``KEEP_BF16_GEMMS`` GEMMs whose BF16 version lowers the mean ``1 - cosine`` most are stored as
``null`` as well.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .config import ModelConfig
from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    GEMMS,
    PROJECTIONS,
    gemm_input_scales,
    projection_name,
    scale_key,
)

CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
CNN_FILE = "3.0.0/train-00000-of-00003.parquet"
ARTICLES, MAX_TOKENS = 256, 512
LONG = ((8, 4096), (2, 16384))
LONG_SOURCE_ARTICLES = 400
OUTLIER_RATIO = 20.0
DEV_ARTICLES = (800, 864)
KEEP_BF16_GEMMS = 6
_PROJECTION_NAME = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(p) for p in PROJECTIONS) + r")$"
)


def module_projection(module_name: str) -> str | None:
    """Scale-file name (``layers.N.<projection>``) of a Hugging Face module, or ``None``."""
    match = _PROJECTION_NAME.search(module_name)
    return None if match is None else f"layers.{match.group(1)}.{match.group(2)}"


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off the projections whose scale is above 20 times the median of their kind."""
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(name.split(".", 2)[2], []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    kept, excluded = {}, []
    for name, value in scales.items():
        if value > OUTLIER_RATIO * median[name.split(".", 2)[2]]:
            excluded.append(name)
        else:
            kept[name] = value
    return kept, sorted(excluded)


def calibration_token_ids(tokenizer, prompts: dict) -> tuple[list[list[int]], list[list[int]]]:
    """Token IDs of the calibration sequences and of the development split."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    table = pq.read_table(path, columns=["article", "highlights"])
    articles = [str(a) for a in table.column("article").to_pylist()]
    highlights = [str(h) for h in table.column("highlights").to_pylist()]
    sequences = []
    for article, highlight in zip(articles[:ARTICLES], highlights[:ARTICLES]):
        sequences.append(tokenizer(prompts["document"] + article).input_ids[:MAX_TOKENS])
        sequences.append(tokenizer(prompts["query"] + highlight).input_ids[:MAX_TOKENS])
    source = articles[ARTICLES : ARTICLES + LONG_SOURCE_ARTICLES]
    stream = tokenizer(prompts["document"] + "\n\n".join(source)).input_ids
    start = 0
    for count, length in LONG:
        for _ in range(count):
            if start + length > len(stream):
                raise RuntimeError("not enough text for the long calibration sequences")
            sequences.append(stream[start : start + length])
            start += length
    first, last = DEV_ARTICLES
    development = [
        tokenizer(prompts["document"] + article).input_ids[:MAX_TOKENS]
        for article in articles[first:last]
    ]
    development += [
        tokenizer(prompts["query"] + highlight).input_ids[:MAX_TOKENS]
        for highlight in highlights[first:last]
    ]
    return sequences, development


def _embed(model, sequences):
    import torch

    rows = []
    with torch.no_grad():
        for ids in sequences:
            tensor = torch.tensor([ids], device="cuda")
            hidden = model(input_ids=tensor, attention_mask=torch.ones_like(tensor))
            mean = hidden.last_hidden_state.float().mean(dim=1)
            rows.append(torch.nn.functional.normalize(mean, dim=-1)[0])
    return torch.stack(rows)


def _fake_fp8(x, scale):
    import torch

    scaled = (x.float() / scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return (scaled.to(torch.float8_e4m3fn).float() * scale).to(x.dtype)


def gemm_projections(first: str) -> list[str]:
    """Scale-file names of the projections of the GEMM named by its first projection."""
    _, layer, projection = first.split(".", 2)
    gemm = next(gemm for gemm in GEMMS if gemm[0] == projection)
    return [projection_name(int(layer), name) for name in gemm]


def rank_gemms(model_dir: Path, layers: int, table: dict, development) -> list[tuple[str, float]]:
    """FP8 GEMMs (first projection name) by the drop of mean ``1 - cosine`` when left BF16."""
    import torch
    from transformers import AutoModel

    reference = (
        AutoModel.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa")
        .cuda()
        .eval()
    )
    expected = _embed(reference, development)
    del reference
    model = (
        AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
        .cuda()
        .eval()
    )
    modules = {}
    for module_name, module in model.named_modules():
        name = module_projection(module_name)
        if name is not None:
            modules[name] = module
    scales = gemm_input_scales(layers, table)
    weights = {}  # projection -> (BF16 weight, simulated FP8 weight)
    for first, scale in scales.items():
        for name in gemm_projections(first):
            weight = modules[name].weight.data.clone()
            row = weight.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            weights[name] = (weight, _fake_fp8(weight, row / FP8_E4M3_MAX))

            def hook(module, inputs, scale=scale):
                return (_fake_fp8(inputs[0], scale), *inputs[1:]) if module.fp8 else None

            modules[name].register_forward_pre_hook(hook)

    def simulate(first: str, fp8: bool) -> None:
        for name in gemm_projections(first):
            modules[name].fp8 = fp8
            modules[name].weight.data.copy_(weights[name][1 if fp8 else 0])

    def loss() -> float:
        return float((1 - (_embed(model, development) * expected).sum(dim=1)).mean())

    for first in scales:
        simulate(first, True)
    base = loss()
    gains = {}
    for first in scales:
        simulate(first, False)
        gains[first] = base - loss()
        simulate(first, True)
    print(f"simulated FP8 mean 1 - cosine on the development split: {base:.4g}")
    return sorted(gains.items(), key=lambda item: -item[1])


def keep_bf16(
    table: dict, ranked: list[tuple[str, float]], count: int = KEEP_BF16_GEMMS
) -> list[str]:
    """Store the ``count`` most sensitive GEMMs as ``null``; return their names."""
    chosen = [first for first, _ in ranked[:count]]
    for first in chosen:
        table.update(dict.fromkeys(gemm_projections(first)))
    return chosen


def calibrate(model_dir: Path, keep: int = KEEP_BF16_GEMMS, output: Path | None = None) -> None:
    """Run ModelOpt FP8 calibration and store the scales under the model-config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_dir = Path(model_dir)
    config = ModelConfig.from_dir(model_dir)
    key = scale_key(config)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sequences, development = calibration_token_ids(tokenizer, config.sentence.prompts)
    model = (
        AutoModel.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa")
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for ids in sequences:
                tensor = torch.tensor([ids], device="cuda")
                calibration_model(input_ids=tensor, attention_mask=torch.ones_like(tensor))

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    scales: dict[str, float] = {}
    for module_name, module in model.named_modules():
        name = module_projection(module_name)
        if name is None:
            continue
        quantizer = getattr(module, "input_quantizer", None)
        amax = None if quantizer is None else quantizer.amax
        if amax is None or not float(amax) > 0.0:
            raise RuntimeError(f"{module_name} has no calibrated activation amax")
        scales[name] = float(amax) / FP8_E4M3_MAX
    expected = config.num_hidden_layers * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    del model
    torch.cuda.empty_cache()
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in BF16: input scale {scales[name]:.4g} is a massive activation")
    entries = {**kept, **dict.fromkeys(excluded)}
    ranked = rank_gemms(model_dir, config.num_hidden_layers, entries, development)
    for first, gain in ranked:
        print(f"GEMM {first}: mean 1 - cosine drops by {gain:.3g} when left BF16")
    for first in keep_bf16(entries, ranked, keep):
        print(
            f"leaving the GEMM of {first} in BF16: mean 1 - cosine drops by {dict(ranked)[first]:.3g}"
        )
    path = output or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(entries.items(), key=_order))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    nulls = sum(value is None for value in entries.values())
    print(f"wrote {len(entries) - nulls} scales and {nulls} BF16 entries for {key!r} to {path}")


def _order(item: tuple[str, object]) -> tuple[int, int]:
    _, layer, projection = item[0].split(".", 2)
    return int(layer), PROJECTIONS.index(projection)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--keep-bf16", type=int, default=KEEP_BF16_GEMMS, help="most sensitive GEMMs left BF16"
    )
    parser.add_argument("--output", type=Path, help="scale file to update (default: the family's)")
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.keep_bf16, args.output)


if __name__ == "__main__":
    main()
