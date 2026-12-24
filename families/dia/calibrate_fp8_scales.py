# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Developer tool: calibrate FP8 activation scales for a Dia model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.dia.calibrate_fp8_scales calibrate \
        --model-dir <Dia checkpoint with audio_tokenizer/> --text <wikitext-2-raw-v1 train parquet>

The transcripts are short phrases of the ``train`` split of ``Salesforce/wikitext``
(``wikitext-2-raw-v1``), made by ``phrases``: 3 to 5 words of a paragraph, every fourth one a
two-speaker ``[S1] ... [S2] ...`` exchange, so that the speech fits the 128-step profile.
The family's evaluation uses phrases of the ``test`` split. ``calibrate`` runs ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) while the upstream model generates speech greedily for
every phrase (encoder, every decoder step and the cross-attention memory), and stores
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
    OUTLIER_RATIO,
    projections,
    scale_key,
)

_PROJECTION_NAME = re.compile(
    r"^model\.(?:encoder\.layers\.\d+\.self_attention|decoder\.layers\.\d+\.(?:self|cross)_attention)"
    r"\.(?:q|k|v|o)_proj$|^model\.(?:encoder|decoder)\.layers\.\d+\.mlp\.(?:gate_up|down)_proj$"
)
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*,?")


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def phrases(lines: list[str], count: int, seed: int = 7) -> list[str]:
    """Short speaker-tagged phrases from WikiText paragraphs (see the module docstring)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    result = []
    for line in lines:
        line = line.strip()
        if len(line) < 60 or line.startswith("=") or not line.isascii():
            continue
        line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
        words = [w for w in line.split() if _WORD.fullmatch(w)]
        if len(words) < 8:
            continue
        k = int(rng.integers(3, 6))
        first = " ".join(words[:k]).rstrip(",")
        if len(result) % 4 == 3:
            result.append(f"[S1] {first}. [S2] {' '.join(words[k : k + 3]).rstrip(',')}.")
        else:
            result.append(f"[S1] {first}.")
        if len(result) == count:
            break
    return result


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection (> ``OUTLIER_RATIO`` x median) by None.

    The kind of a projection is the same stem in every encoder layer, or in every decoder layer.
    """
    kinds: dict[str, dict[str, float]] = {}
    for name, value in scales.items():
        kinds.setdefault(re.sub(r"\.layers\.\d+\.", ".*.", name), {})[name] = value
    marked: dict[str, float | None] = dict(scales)
    for kind in kinds.values():
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, text: Path, count: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import pyarrow.parquet as pq
    import torch
    from transformers import DiaForConditionalGeneration, DiaTokenizer

    cfg = json.loads((model_dir / "config.json").read_text())
    prompts = phrases(pq.read_table(text).column("text").to_pylist(), count)
    tokenizer = DiaTokenizer.from_pretrained(model_dir)
    model = DiaForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32)
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for prompt in prompts:
                ids = torch.tensor([tokenizer.encode(prompt, add_special_tokens=False)]).cuda()
                calibration_model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    do_sample=False,
                    guidance_scale=1.0,
                    max_new_tokens=128,
                )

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
    print(f"wrote {len(marked)} entries for {scale_key(cfg)!r} from {len(prompts)} phrases")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--text", type=Path, required=True)
    run.add_argument("--phrases", type=int, default=64)
    args = parser.parse_args()
    calibrate(args.model_dir, args.text, args.phrases)


if __name__ == "__main__":
    main()
