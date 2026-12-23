# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate the FP8 expert activation scales of a Mellum checkpoint.

Not used when building an engine. Calibrate each supported checkpoint once and commit the
updated ``fp8_activation_scales.json``::

    python -m families.mellum.calibrate_fp8_scales fetch \\
        --model-dir <original BF16 checkpoint> --out samples.jsonl
    python -m families.mellum.calibrate_fp8_scales calibrate \\
        --model-dir <original BF16 checkpoint> --samples samples.jsonl

``fetch`` writes 512 token sequences: the first 384 cnn_dailymail 3.0.0 training articles (up
to 512 tokens) and 128 Python standard library modules of at least 1024 tokens (every fourth
one up to 1024 tokens, the others up to 512; every fourth module is skipped and left for
evaluation). ``calibrate`` runs the BF16 model in PyTorch over them and records the largest
absolute gate/up input of the routed experts of every layer over all tokens (the ModelOpt
``max`` statistic; ModelOpt does not wrap the fused 3-D expert parameters). It stores
``amax / 448`` per layer under the checkpoint key.
``fetch`` needs network access; ``calibrate`` needs a GPU with room for the BF16 model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    scale_key,
    scale_name,
)

_DATASET = "abisee/cnn_dailymail"
_TRAIN_SHARD = "3.0.0/train-00000-of-00003.parquet"
_ARTICLES = 384
_MODULES = 128


def module_limit(index: int) -> int:
    """Every fourth code sample is a long one, so the static scales cover longer contexts."""
    return 1024 if index % 4 == 0 else 512


def code_samples(tokenizer, paths: list[Path]) -> list[list[int]]:
    """Token ids of the calibration modules; every fourth module stays out for evaluation."""
    samples = []
    for index, path in enumerate(paths):
        ids = tokenizer(path.read_text(errors="ignore")).input_ids
        if len(ids) < 1024 or index % 4 == 3:
            continue
        samples.append(ids[: module_limit(len(samples))])
        if len(samples) == _MODULES:
            break
    return samples


def fetch_samples(model_dir: Path, out: Path) -> None:
    """Write the calibration token sequences as JSONL."""
    import sysconfig

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    path = hf_hub_download(_DATASET, _TRAIN_SHARD, repo_type="dataset")
    articles = pq.read_table(path, columns=["article"]).column("article").to_pylist()
    rows = [tokenizer(text).input_ids[:512] for text in articles[:_ARTICLES]]
    stdlib = sorted(Path(sysconfig.get_paths()["stdlib"]).glob("*.py"))
    rows += code_samples(tokenizer, stdlib)
    out.write_text("".join(json.dumps({"ids": ids}) + "\n" for ids in rows), encoding="utf-8")
    print(f"wrote {len(rows)} samples to {out}")


def expert_amax(model, samples: list[list[int]]) -> dict[str, float]:
    """Largest gate/up input of the routed experts per layer."""
    import torch
    from transformers.models.mellum import modeling_mellum

    amax: dict[str, float] = {}
    original = modeling_mellum.MellumExperts.forward

    def forward(self, hidden_states, top_k_index, top_k_weights):
        """The reference expert forward with the input amax recorded."""
        name = scale_name(self.calibration_layer)
        amax[name] = max(amax.get(name, 0.0), float(hidden_states.abs().amax()))
        return original(self, hidden_states, top_k_index, top_k_weights)

    modeling_mellum.MellumExperts.forward = forward
    try:
        for index, layer in enumerate(model.model.layers):
            layer.mlp.experts.calibration_layer = index
        with torch.no_grad():
            for ids in samples:
                model(torch.tensor([ids], device=model.device))
    finally:
        modeling_mellum.MellumExperts.forward = original
    return amax


def calibrate(model_dir: Path, samples: Path, out: Path | None = None) -> None:
    """Calibrate the BF16 checkpoint and store its scales under its key."""
    import torch
    from transformers import AutoModelForCausalLM

    cfg = json.loads((model_dir / "config.json").read_text())
    rows = [
        json.loads(line)["ids"] for line in samples.read_text(encoding="utf-8").splitlines() if line
    ]
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).cuda().eval()
    key = scale_key(cfg, model.model.norm.weight.detach().float().cpu().numpy())
    amax = expert_amax(model, rows)
    expected = [scale_name(layer) for layer in range(cfg["num_hidden_layers"])]
    missing = [name for name in expected if not amax.get(name, 0.0) > 0]
    if missing:
        raise RuntimeError(f"no calibrated activation amax for {missing}")
    scales = {name: amax[name] / FP8_E4M3_MAX for name in expected}
    path = out or Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = scales
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--model-dir", type=Path, required=True)
    fetch.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--samples", type=Path, required=True)
    run.add_argument("--out", type=Path, default=None, help="scale file (default: the family file)")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_samples(args.model_dir, args.out)
    else:
        calibrate(args.model_dir, args.samples, args.out)


if __name__ == "__main__":
    main()
