# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of a T5Gemma checkpoint.

Not used when building an engine. Run once per supported model config on a GPU and commit
the updated ``fp8_activation_scales.json``::

    python -m families.t5gemma.calibrate_fp8_scales --model-dir <original checkpoint>

The tool runs the float32 Transformers ``T5GemmaForConditionalGeneration`` over the
calibration sources (encoder) and its own greedy outputs (decoder, up to 96 tokens) and records
``max(abs(input)) / 448`` of every quantized projection with forward pre-hooks (the
statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).

Calibration sources (pinned dataset revision): 48 chat-template requests (summarize,
translate, list the facts) over articles cut from the ``cnn_dailymail`` 3.0.0 train split,
32 of up to 128 tokens (the default profile) and 16 of up to 512 tokens (the largest
profile).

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
SOURCES = ((32, 128), (16, 512))
INSTRUCTIONS = (
    "Summarize in one sentence:",
    "Translate into French:",
    "List the key facts in this text:",
)
TARGET_TOKENS = 96
OUTLIER_RATIO = 20.0
_PROJECTION_NAME = re.compile(
    r"(model\.(?:en|de)coder\.layers\.\d+\.(?:self_attn|cross_attn|mlp)\.\w+_proj)$"
)


def module_projection(module_name: str, names) -> str | None:
    """Scale-file name (the checkpoint module name) of a Transformers module, or ``None``."""
    match = _PROJECTION_NAME.search(module_name)
    return match.group(1) if match is not None and match.group(1) in names else None


def _kind(name: str) -> str:
    """Projection kind: the stack, the block and the projection (``encoder.self_attn.k_proj``)."""
    _, stack, _, _, block, projection = name.split(".")
    return f"{stack}.{block}.{projection}"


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
    """Token IDs of the chat-template calibration requests."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(CNN[0], CNN_FILE, revision=CNN[1], repo_type="dataset")
    articles = pq.read_table(path, columns=["article"]).column(0).to_pylist()
    sources = []
    article = 0
    for count, limit in SOURCES:
        for _ in range(count):
            instruction = INSTRUCTIONS[len(sources) % len(INSTRUCTIONS)]
            words = str(articles[article]).split()
            article += 1
            while True:
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": f"{instruction} {' '.join(words)}"}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=False,
                )
                if len(ids) <= limit:
                    break
                words = words[: max(1, int(len(words) * min(0.95, limit / len(ids))))]
            sources.append(list(ids))
    return sources


def calibrate(model_dir: Path) -> None:
    """Record the input amax of every projection and store the scales under the config key."""
    import torch
    from transformers import AutoTokenizer, T5GemmaForConditionalGeneration

    from .config import parse_config, parse_json_object

    model_dir = Path(model_dir)
    raw = parse_json_object((model_dir / "config.json").read_bytes())
    generation_path = model_dir / "generation_config.json"
    generation = (
        parse_json_object(generation_path.read_bytes()) if generation_path.is_file() else {}
    )
    config = parse_config(raw, generation, 128)
    key = scale_key(config)
    names = set(projections(config))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    sources = calibration_sources(tokenizer)
    model = T5GemmaForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()
    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].detach().abs().max())
            amax[name] = max(amax.get(name, 0.0), value)

        return record

    for module_name, module in model.named_modules():
        name = module_projection(module_name, names)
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
            )
    expected = len(names)
    if len(amax) != expected or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {expected}")
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in bf16: input scale {scales[name]:.4g} is a massive activation")
    entries = {**kept, **dict.fromkeys(excluded)}
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: entries[name] for name in projections(config)}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} bf16 entries for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    calibrate(parser.parse_args(argv).model_dir)


if __name__ == "__main__":
    main()
