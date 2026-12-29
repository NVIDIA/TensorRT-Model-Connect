# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Ultrabert projections.

Users never run this; the build reads the committed ``fp8_activation_scales.json``.
It runs the FP32 reference encoder of ``tests/reference`` over calibration text (WikiText-2
training paragraphs and the checkpoint's router questions), records the largest input
magnitude of every projection and writes ``amax / 448`` under the model's key. A projection
whose input range is more than ``OUTLIER_RATIO`` times the median of its kind is written as
``null`` and stays fp16.

    python -m families.ultrabert.calibrate_fp8_scales --model-dir <checkpoint>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    PROJECTIONS,
    module_names,
    scale_key,
)

OUTLIER_RATIO = 20.0
WIKITEXT = ("Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3")
WIKITEXT_FILE = "wikitext-2-raw-v1/train-00000-of-00001.parquet"


def calibration_texts(model_dir: Path, paragraphs: int = 512, questions: int = 128) -> list[str]:
    """WikiText-2 training paragraphs (every n-th) and router questions of the checkpoint."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(WIKITEXT[0], WIKITEXT_FILE, repo_type="dataset", revision=WIKITEXT[1])
    rows = [str(r).strip() for r in pq.read_table(path).column("text").to_pylist()]
    rows = [r for r in rows if len(r) > 300 and not r.startswith("=")]
    texts = rows[:: max(1, len(rows) // paragraphs)][:paragraphs]
    found: list[str] = []
    _strings(json.loads((model_dir / "router_questions.json").read_text(encoding="utf-8")), found)
    return texts + list(dict.fromkeys(found))[0::2][:questions]


def _strings(value, out: list[str]) -> None:
    if isinstance(value, str):
        if len(value) > 15 and " " in value:
            out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _strings(item, out)
    elif isinstance(value, list):
        for item in value:
            _strings(item, out)


def scales_from_amax(amax: dict[str, float], num_layers: int) -> dict[str, float | None]:
    """``amax / 448`` per projection; ``None`` for outliers of their kind or a zero range."""
    names = module_names(num_layers)
    missing = [name for name in names if name not in amax]
    if missing:
        raise ValueError(f"calibration recorded no input for {missing[0]}")
    table: dict[str, float | None] = {}
    for stem in PROJECTIONS:
        kind = [name for name in names if name.endswith("." + stem)]
        median = float(np.median([amax[name] for name in kind]))
        for name in kind:
            value = float(amax[name])
            outlier = not np.isfinite(value) or value <= 0 or value > OUTLIER_RATIO * median
            table[name] = None if outlier else value / FP8_E4M3_MAX
    return {name: table[name] for name in names}


def record_amax(model_dir: Path, texts: list[str], max_tokens: int = 192, device=None):
    """Largest absolute input of every projection over ``texts`` (FP32 reference encoder)."""
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer

    from .tests.reference.configuration_ultrabert import UltrabertConfig
    from .tests.reference.modeling_ultrabert import UltrabertModel

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    config = UltrabertConfig.from_dict(json.loads((model_dir / "config.json").read_text()))
    model = UltrabertModel._from_config(config, attn_implementation="eager")
    tensors = load_file(str(model_dir / "model.safetensors"), device="cpu")
    model.load_state_dict(
        {k.removeprefix("encoder."): v for k, v in tensors.items() if k.startswith("encoder.")},
        strict=True,
    )
    model = model.float().eval().to(device)
    amax: dict[str, float] = {}
    hooks = []
    wanted = set(module_names(config.num_hidden_layers))
    for name, module in model.named_modules():
        if name in wanted:

            def hook(_module, inputs, name=name):
                value = float(inputs[0].detach().abs().max())
                amax[name] = max(amax.get(name, 0.0), value)

            hooks.append(module.register_forward_pre_hook(hook))
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    with torch.inference_mode():
        for text in texts:
            ids = tokenizer.encode(text).ids[:max_tokens]
            inputs = torch.tensor([ids], device=device)
            model(input_ids=inputs, attention_mask=torch.ones_like(inputs))
    for hook in hooks:
        hook.remove()
    return amax, config.num_hidden_layers


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).with_name(ACTIVATION_SCALES_FILENAME)
    )
    args = parser.parse_args(argv)
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    from safetensors.numpy import load_file

    weights = {
        k.removeprefix("encoder."): v
        for k, v in load_file(str(args.model_dir / "model.safetensors")).items()
        if k.startswith("encoder.")
    }
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    key = scale_key(cfg, weights)
    amax, layers = record_amax(args.model_dir, calibration_texts(args.model_dir))
    table = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    table[key] = scales_from_amax(amax, layers)
    args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    skipped = [name for name, value in table[key].items() if value is None]
    print(f"wrote {len(table[key])} scales for {key}; fp16 outliers: {skipped}")


if __name__ == "__main__":
    main()
