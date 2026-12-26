# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a T5Gemma 2 checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.t5gemma2.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Transformers ``T5Gemma2ForConditionalGeneration`` over the
calibration sources (encoder) and its own greedy outputs (decoder, up to 96 tokens) and records
``max(abs(input)) / 448`` of every quantized projection with forward pre-hooks (the
statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).

Calibration sources (pinned dataset revision): 48 requests (summarize, translate, continue)
over articles cut from the ``cnn_dailymail`` 3.0.0 train split, 32 of up to 64 tokens (the
default profile) and 16 of up to 512 tokens (the largest profile).

A projection whose scale is more than 20 times the median of the same projection in the
other layers has a massive activation: it is stored as ``null`` and stays bf16.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projections, scale_key

CNN = ("abisee/cnn_dailymail", "96df5e686bee6baa90b8bee7c28b81fa3fa6223d")
CNN_FILE = "3.0.0/train-00000-of-00003.parquet"
SOURCES = ((32, 64), (16, 512))
INSTRUCTIONS = ("Summarize:", "Translate English to German:", "Continue the story:")
TARGET_TOKENS = 96
OUTLIER_RATIO = 20.0
_PROJECTION_NAME = re.compile(
    r"(model\.(?:en|de)coder\.(?:text_model\.)?layers\.\d+\.mlp\.\w+_proj)$"
)


def module_projection(module_name: str) -> str | None:
    """Scale-file name (the checkpoint module name) of a Transformers module, or ``None``."""
    match = _PROJECTION_NAME.search(module_name)
    return None if match is None else match.group(1).replace(".text_model.", ".")


def _kind(name: str) -> str:
    """Projection kind: the stack and the projection (``decoder.mlp.down_proj``)."""
    parts = name.split(".")
    return ".".join([parts[1], *parts[4:]])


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


def calibration_sources(tokenizer) -> list[list[int]]:
    """Token IDs of the calibration requests."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    articles = pq.read_table(path, columns=["article"]).column(0).to_pylist()
    sources = []
    for count, limit in SOURCES:
        for _ in range(count):
            instruction = INSTRUCTIONS[len(sources) % len(INSTRUCTIONS)]
            words = str(articles[len(sources)]).split()
            while True:
                ids = tokenizer(f"{instruction} {' '.join(words)}")["input_ids"]
                if len(ids) <= limit:
                    break
                words = words[: max(1, int(len(words) * min(0.95, limit / len(ids))))]
            sources.append(list(ids))
    return sources


def calibrate(model_dir: Path) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    encoder, decoder = cfg["encoder"]["text_config"], cfg["decoder"]
    key = scale_key(encoder, decoder)
    names = projections(encoder["num_hidden_layers"], decoder["num_hidden_layers"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sources = calibration_sources(tokenizer)
    model = T5Gemma2ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    # ``float()`` also converts the bf16 buffers of the checkpoint config.
    model = model.float().cuda().eval()
    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].detach().abs().max())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    for module_name, module in model.named_modules():
        name = module_projection(module_name)
        if name is not None and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(name))
    with torch.inference_mode():
        for ids in sources:
            source = torch.tensor([ids], device="cuda")
            # Greedy decoding runs the decoder on its own outputs, one token at a time.
            model.generate(
                input_ids=source,
                attention_mask=torch.ones_like(source),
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
