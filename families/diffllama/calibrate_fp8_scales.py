# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a DiffLlama model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.diffllama.calibrate_fp8_scales calibrate \
        --model-dir <original DiffLlama checkpoint> --text <wikitext-2-raw-v1 train parquet>

The text is the ``train`` split of ``Salesforce/wikitext`` (``wikitext-2-raw-v1``); the
family's evaluation uses the ``test`` split, so the two are disjoint. The split is joined,
tokenized with the checkpoint's tokenizer and cut into ``--windows`` evenly spaced windows of
``WINDOW`` tokens (the default sequence profile), each starting with the BOS token.
``calibrate`` runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) over the windows and stores
``input_quantizer.amax / 448`` of every projection under the model-config key (see
``quantization.scale_key``). A projection whose scale is more than ``OUTLIER_RATIO`` times
the median of its kind is stored as ``null`` and is not quantized. Calibration needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

WINDOW = 64
_PROJECTION_NAME = re.compile(
    r"^model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def text_windows(ids: list[int], bos: int, count: int, length: int = WINDOW) -> list[list[int]]:
    """``count`` evenly spaced windows of ``length`` tokens, each starting with ``bos``."""
    step = (len(ids) - length) // count
    if step < 1:
        raise ValueError("not enough calibration text for the requested windows")
    return [[bos] + ids[i * step : i * step + length - 1] for i in range(count)]


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection (> ``OUTLIER_RATIO`` x median) by None."""
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        pattern = re.compile(rf"model\.layers\.\d+\.{re.escape(stem)}")
        kind = {name: v for name, v in scales.items() if pattern.fullmatch(name)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, text: Path, windows: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer, DiffLlamaForCausalLM

    cfg = json.loads((model_dir / "config.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    ids = tokenizer("".join(pq.read_table(text).column("text").to_pylist()))["input_ids"]
    if ids and ids[0] == tokenizer.bos_token_id:
        ids = ids[1:]
    batches = text_windows(ids, tokenizer.bos_token_id, windows)
    model = DiffLlamaForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for window in batches:
                calibration_model(input_ids=torch.tensor([window]).cuda(), use_cache=False)

    model = mtq.quantize(model, mtq.FP8_DEFAULT_CFG, forward_loop)
    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            scales[internal] = float(amax) / FP8_E4M3_MAX
    expected = set(projections(cfg))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {len(expected - set(scales))} projections")
    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[scale_key(cfg)] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {scale_key(cfg)!r} from {len(batches)} windows")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--text", type=Path, required=True)
    run.add_argument("--windows", type=int, default=512)
    args = parser.parse_args()
    calibrate(args.model_dir, args.text, args.windows)


if __name__ == "__main__":
    main()
