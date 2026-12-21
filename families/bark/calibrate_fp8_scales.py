# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a Bark model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.bark.calibrate_fp8_scales fetch --out sentences.txt
    python -m families.bark.calibrate_fp8_scales calibrate \
        --model-dir <original Bark checkpoint> --sentences sentences.txt

``fetch`` writes LibriSpeech validation transcripts (one sentence per line).
``calibrate`` loads the model with Hugging Face transformers and synthesizes every sentence
(semantic, coarse and fine stages) with forward pre-hooks on the projections, recording the
maximum absolute input of each. It stores ``max(abs(input)) / 448`` per projection under the
model-config key (see ``quantization.scale_key``). The fused attention input projection
(``att_proj``) feeds ``w_q``, ``w_k`` and ``w_v``, so the three share one scale. ModelOpt's
``FP8_DEFAULT_CFG`` records the same statistic but cannot wrap Bark's three chained
``generate`` stages. ``fetch`` needs network access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, STAGES, projection_names

_DATASET = "openslr/librispeech_asr"
# Dataset revision the committed scales were calibrated with.
_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
_SPLITS = {"clean": "clean/validation/0000.parquet", "other": "other/validation/0000.parquet"}

# Hugging Face attribute of each stage.
_HF_STAGE = {"semantic": "semantic", "coarse": "coarse_acoustics", "fine": "fine_acoustics"}
_MODULE = re.compile(
    r"^(?P<stage>semantic|coarse_acoustics|fine_acoustics)\.layers\.(?P<layer>\d+)\."
    r"(?:(?P<qkv>attn\.att_proj)|(?P<o>attn\.out_proj)|(?P<fc1>mlp\.in_proj)|(?P<fc2>mlp\.out_proj))$"
)
_STAGE_OF = {value: key for key, value in _HF_STAGE.items()}


def weight_names(module_name: str) -> list[str]:
    """Scale-file names fed by a Hugging Face module path (none when it is not a projection)."""
    match = _MODULE.match(module_name)
    if match is None:
        return []
    prefix = f"{_STAGE_OF[match.group('stage')]}.layer.{match.group('layer')}"
    if match.group("qkv"):
        return [f"{prefix}.w_q", f"{prefix}.w_k", f"{prefix}.w_v"]
    if match.group("o"):
        return [f"{prefix}.w_o"]
    return [f"{prefix}.w_fc1" if match.group("fc1") else f"{prefix}.w_fc2"]


def shape_key(config) -> str:
    """Model-config key of a Hugging Face Bark config (same format as ``quantization.scale_key``)."""
    parts = []
    for stage in STAGES:
        sub = getattr(config, f"{_HF_STAGE[stage]}_config")
        parts.append(f"{stage[0]}{int(sub.hidden_size)}x{int(sub.num_layers)}")
    return "bark-" + "-".join(parts)


def fetch_sentences(out: Path, count: int) -> None:
    """Write ``count`` LibriSpeech validation sentences of 6 to 22 words, one per line."""
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    sentences: list[str] = []
    per_split = count // len(_SPLITS) + 1
    for parquet_path in _SPLITS.values():
        local = hf_hub_download(
            _DATASET, parquet_path, repo_type="dataset", revision=_DATASET_REVISION
        )
        rows = parquet.read_table(local, columns=["text"]).to_pylist()
        kept = [r["text"].lower().strip() for r in rows if 6 <= len(r["text"].split()) <= 22]
        sentences += [text[0].upper() + text[1:] + "." for text in kept[:per_split]]
    out.write_text("\n".join(sentences[:count]) + "\n", encoding="utf-8")
    print(f"wrote {min(count, len(sentences))} sentences to {out}")


def calibrate(model_dir: Path, sentences_file: Path, seed: int) -> None:
    """Synthesize the sentences with hooks on every projection and store the scales."""
    import torch
    from transformers import AutoProcessor, BarkModel

    sentences = [s for s in sentences_file.read_text(encoding="utf-8").splitlines() if s.strip()]
    processor = AutoProcessor.from_pretrained(model_dir)
    model = BarkModel.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()
    key = shape_key(model.config)

    amax: dict[str, float] = {}

    def make_hook(names: list[str]):
        def hook(_module, inputs):
            value = float(inputs[0].detach().abs().max())
            for name in names:
                amax[name] = max(amax.get(name, 0.0), value)

        return hook

    handles = []
    for name, module in model.named_modules():
        names = weight_names(name)
        if names:
            handles.append(module.register_forward_pre_hook(make_hook(names)))

    torch.manual_seed(seed)
    with torch.no_grad():
        for index, text in enumerate(sentences):
            inputs = processor(text, return_tensors="pt").to("cuda")
            model.generate(**inputs)
            print(f"[{index + 1}/{len(sentences)}]", flush=True)
    for handle in handles:
        handle.remove()

    layers = {
        stage: int(getattr(model.config, f"{_HF_STAGE[stage]}_config").num_layers)
        for stage in STAGES
    }
    expected = projection_names(
        {f"_{stage}_cfg": {"num_layers": count} for stage, count in layers.items()}
    )
    scales = {name: amax[name] / FP8_E4M3_MAX for name in expected if amax.get(name, 0.0) > 0}
    if len(scales) != len(expected):
        raise RuntimeError(
            f"calibrated {len(scales)} of {len(expected)} projections; refusing a partial table"
        )
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--count", type=int, default=48)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--sentences", type=Path, required=True)
    run.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_sentences(args.out, args.count)
    else:
        calibrate(args.model_dir, args.sentences, args.seed)


if __name__ == "__main__":
    main()
