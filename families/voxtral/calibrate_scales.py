# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Voxtral language model.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.voxtral.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

Each JSONL line holds ``audio`` (a 16 kHz mono WAV path), ``language`` and
``answer`` (the reference transcript). The original checkpoint runs in PyTorch
(float32) under ModelOpt ``FP8_DEFAULT_CFG`` (max calibration; the audio tower,
the projector and the head stay disabled) over the checkpoint's transcription
request followed by the teacher-forced transcript, so the language model sees
audio rows, prompt rows and transcript rows. The file stores
``input_quantizer.amax / 448`` of every language-model projection; a scale more
than 20 times the median of its kind is stored as ``null`` (that projection
stays unquantized).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, STEMS


OUTLIER_RATIO = 20.0
UNQUANTIZED = ("*audio_tower*", "*multi_modal_projector*", "*lm_head*")
_PROJECTION = re.compile(
    r"language_model\.(?:model\.)?layers\.(\d+)\.("
    + "|".join(re.escape(hf) for hf, _ in PROJECTIONS)
    + r")$"
)


def drop_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace a scale above ``OUTLIER_RATIO`` x the median of its projection kind with None."""
    result: dict[str, float | None] = dict(scales)
    for _, stem in PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith("." + stem)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def projection_name(module_name: str) -> str | None:
    """``layer.N.<stem>`` of a language-model projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def calibrate(model_dir: Path, samples: list[dict], out: Path | None = None) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration; return the stored entry (outliers as None) and the raw scales."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import VoxtralForConditionalGeneration, VoxtralProcessor

    from .checkpoint import Checkpoint
    from .config import load_json, parse_config
    from .quantization import final_norm_head, scale_key

    config = parse_config(load_json((model_dir / "config.json").read_text(), "config.json"))
    processor = VoxtralProcessor.from_pretrained(model_dir)
    model = (
        VoxtralForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32)
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for sample in samples:
                batch = processor.apply_transcription_request(
                    audio=sample["audio"], model_id=str(model_dir), language=sample["language"]
                )
                answer = processor.tokenizer.encode(sample["answer"], add_special_tokens=False)
                ids = torch.cat(
                    [batch["input_ids"], torch.tensor([answer], dtype=batch["input_ids"].dtype)], 1
                ).cuda()
                calibration_model(
                    input_ids=ids,
                    input_features=batch["input_features"].cuda(),
                    attention_mask=torch.ones_like(ids),
                )

    quant_cfg = {
        **mtq.FP8_DEFAULT_CFG,
        "quant_cfg": [
            *mtq.FP8_DEFAULT_CFG["quant_cfg"],
            *({"quantizer_name": name, "enable": False} for name in UNQUANTIZED),
        ],
    }
    model = mtq.quantize(model, quant_cfg, forward_loop)
    scales = {}
    for name, module in model.named_modules():
        key = projection_name(name)
        if key is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is None or not float(amax) > 0:
            raise RuntimeError(f"{name} has no calibrated activation amax")
        scales[key] = float(amax) / FP8_E4M3_MAX
    expected = config.text.num_hidden_layers * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    norm = Checkpoint(model_dir).vector("language_model.model.norm.weight", config.text.hidden_size)
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(config)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="JSONL with audio (WAV path), language and answer",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    samples = [json.loads(line) for line in args.samples.read_text().splitlines() if line]
    entry, _ = calibrate(args.model_dir, samples, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
