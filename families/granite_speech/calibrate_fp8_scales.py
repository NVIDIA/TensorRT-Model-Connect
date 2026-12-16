# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static activation scales of a Granite Speech model config.

Not used when building an engine. Run once per supported model config on a GPU and commit the
updated ``fp8_activation_scales.json``::

    python -m families.granite_speech.calibrate_fp8_scales --model-dir <original BF16 checkpoint>

The tool loads the checkpoint as the Hugging Face ``GraniteSpeechForConditionalGeneration`` in
BF16, wraps its language model with ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) and
transcribes the calibration clips with the model card's prompt and greedy decoding (up to 200
new tokens), so the projections see both the prompt with its audio rows and decode-time
activations. It stores ``input_quantizer.amax / 448`` of every decoder projection under the
model-config key (``quantization.scale_key``).

Calibration audio (pinned dataset revision, LibriSpeech validation, not the test sets the
quality is measured on): the first ``CLIPS_PER_SPLIT`` clips of at most 30 s of the clean and
other validation splits, plus long clips made by joining the next clips (``LONG_SECONDS``: six
of 120 s and two of 360 s, close to the 387.6 s a 4,096-position bundle accepts), so the static
scales also cover long prompts.

A projection whose scale is more than ``OUTLIER_RATIO`` times the median of the same projection
in the other layers has an outlier activation: it is stored as ``null`` and stays BF16.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, scale_key

LIBRISPEECH = ("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1")
SPLITS = ("clean/validation/0000.parquet", "other/validation/0000.parquet")
CLIPS_PER_SPLIT, MAX_SECONDS = 128, 30.0
LONG_SECONDS = (120.0,) * 6 + (360.0,) * 2
SAMPLE_RATE = 16000
MAX_NEW_TOKENS = 200
OUTLIER_RATIO = 20.0
_PROJECTION_NAME = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(" + "|".join(re.escape(p) for p in PROJECTIONS) + r")$")


def module_projection(module_name: str) -> str | None:
    """Scale-file name (``layers.N.<projection>``) of a language-model module, or ``None``."""
    if "language_model" not in module_name:
        return None
    match = _PROJECTION_NAME.search(module_name)
    return None if match is None else f"layers.{match.group(1)}.{match.group(2)}"


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    """Split off the projections whose scale is above ``OUTLIER_RATIO`` times the median of their kind."""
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


def calibration_clips():
    """The short validation clips and the long clips joined from the following ones."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile
    from huggingface_hub import hf_hub_download

    clips, rest = [], []
    for file in SPLITS:
        path = hf_hub_download(LIBRISPEECH[0], file, revision=LIBRISPEECH[1], repo_type="dataset")
        taken = 0
        for row in pq.read_table(path, columns=["audio"]).column("audio").to_pylist():
            samples, rate = soundfile.read(io.BytesIO(row["bytes"]), dtype="float32")
            if rate != SAMPLE_RATE or samples.ndim != 1:
                continue
            if taken < CLIPS_PER_SPLIT and samples.shape[0] <= MAX_SECONDS * rate:
                clips.append(samples)
                taken += 1
            elif taken >= CLIPS_PER_SPLIT:
                rest.append(samples)
        if taken < CLIPS_PER_SPLIT:
            raise RuntimeError(f"{file} has only {taken} usable clips")
    joined = np.concatenate(rest)
    ends = np.cumsum([int(seconds * SAMPLE_RATE) for seconds in LONG_SECONDS])
    if joined.shape[0] < ends[-1]:
        raise RuntimeError("not enough audio for the long calibration clips")
    clips += [joined[end - int(seconds * SAMPLE_RATE):end] for seconds, end in zip(LONG_SECONDS, ends)]
    return clips


def calibrate(model_dir: Path) -> None:
    """Run ModelOpt FP8 calibration and store the scales under the model-config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    from . import config as config_module
    from .checkpoint import Checkpoint
    from .prompt import AUDIO_TOKEN, INSTRUCTION

    cfg = config_module.resolve(model_dir)
    with Checkpoint(model_dir, cfg) as ckpt:
        key = scale_key(cfg.text, ckpt.tensor("language_model.model.norm.weight"))
    processor = AutoProcessor.from_pretrained(str(model_dir))
    chat = [{"role": "user", "content": AUDIO_TOKEN + INSTRUCTION}]
    prompt = processor.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    clips = calibration_clips()
    model = AutoModelForSpeechSeq2Seq.from_pretrained(str(model_dir), dtype=torch.bfloat16).cuda().eval()

    def forward_loop(_) -> None:
        with torch.no_grad():
            for samples in clips:
                inputs = processor(prompt, torch.from_numpy(samples)[None], device="cpu",
                                   return_tensors="pt").to("cuda")
                model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1)

    # Only the language model is wrapped; the audio encoder and projector stay BF16.
    language_model = next(module for name, module in model.named_modules() if name.endswith("language_model"))
    mtq.quantize(language_model, mtq.FP8_DEFAULT_CFG, forward_loop)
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
    expected = cfg.text.num_layers * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    kept, excluded = split_outlier_scales(scales)
    for name in excluded:
        print(f"leaving {name} in BF16: input scale {scales[name]:.4g} is an outlier")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted({**kept, **dict.fromkeys(excluded)}.items(), key=_order))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(kept)} scales and {len(excluded)} BF16 entries for {key!r} to {path}")


def _order(item: tuple[str, object]) -> tuple[int, int]:
    _, layer, projection = item[0].split(".", 2)
    return int(layer), PROJECTIONS.index(projection)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    calibrate(parser.parse_args(argv).model_dir)


if __name__ == "__main__":
    main()
