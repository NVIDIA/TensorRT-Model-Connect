# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the VibeVoice-ASR decoder.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.vibevoice_asr.calibrate_scales --model-dir <transformers-layout checkpoint> \\
        --family-dir <original checkpoint> --audio <wav> [<wav> ...]

The transformers implementation (``VibeVoiceAsrForConditionalGeneration``, BF16,
sigma-VAE mean, the layout of ``microsoft/VibeVoice-ASR-HF``, the same weights as
the original checkpoint) transcribes each clip greedily, so the decoder sees the
prompt, speech and transcript rows the engine sees. Forward pre-hooks record
``max(abs(input))`` of every decoder projection; the file stores that maximum
divided by 448 (the statistic of ModelOpt ``FP8_DEFAULT_CFG`` max calibration).
A scale more than 20 times the median of its kind is stored as ``null`` (that
projection stays BF16). The entry is keyed by the decoder config and the first
values of the final norm weight of the original checkpoint the family builds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import statistics

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, PROJECTIONS, STEMS


OUTLIER_RATIO = 20.0
SAMPLE_RATE = 24000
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
    """``layer.N.<stem>`` of a decoder projection module name, else None."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return None
    return f"layer.{match.group(1)}.{STEMS[match.group(2)]}"


def read_audio(path: Path):
    """Mono 16-bit PCM as float32 in [-1, 1), resampled to 24 kHz (polyphase)."""
    from math import gcd
    import wave

    import numpy as np
    from scipy.signal import resample_poly

    with wave.open(str(path)) as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError(f"{path} must be mono 16-bit PCM")
        rate = handle.getframerate()
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")
    audio = samples.astype(np.float32) / 32768.0
    if rate != SAMPLE_RATE:
        common = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // common, rate // common).astype(np.float32)
    return audio


def calibrate(
    model_dir: Path, family_dir: Path, audio: list[Path], out: Path | None = None
) -> tuple[dict, dict]:
    """Record the input maxima; return the stored entry (outliers as None) and the raw scales."""
    import torch
    from transformers import (
        VibeVoiceAsrConfig,
        VibeVoiceAsrForConditionalGeneration,
        VibeVoiceAsrProcessor,
    )

    from .checkpoint import _open_safetensors, load_config
    from .quantization import final_norm_head, scale_key

    decoder = load_config(family_dir).decoder
    config = VibeVoiceAsrConfig.from_pretrained(model_dir)
    config.acoustic_tokenizer_encoder_config.vae_std = 0.0
    model = VibeVoiceAsrForConditionalGeneration.from_pretrained(
        model_dir, config=config, dtype=torch.bfloat16
    )
    model = model.to("cuda").eval()
    processor = VibeVoiceAsrProcessor.from_pretrained(model_dir)
    maxima: dict[str, float] = {}
    hooks = []
    for name, module in model.named_modules():
        key = projection_name(name)
        if key is None:
            continue

        def record(module, args, key=key):
            maxima[key] = max(maxima.get(key, 0.0), float(args[0].detach().abs().max()))

        hooks.append(module.register_forward_pre_hook(record))
    try:
        with torch.inference_mode():
            for path in audio:
                inputs = processor.apply_transcription_request(audio=read_audio(path))
                inputs = inputs.to(model.device, dtype=model.dtype)
                model.generate(**inputs, do_sample=False)
    finally:
        for hook in hooks:
            hook.remove()
    expected = decoder.num_layers * len(PROJECTIONS)
    if len(maxima) != expected or not all(value > 0 for value in maxima.values()):
        raise RuntimeError(
            f"calibrated {len(maxima)} of {expected} projections, or one saw no data"
        )
    scales = {name: value / FP8_E4M3_MAX for name, value in maxima.items()}
    weights = _open_safetensors(family_dir)
    try:
        norm = weights.bf16("model.language_model.norm.weight", (decoder.hidden_size,))
    finally:
        weights.close()
    entry = {
        "final_norm_head": final_norm_head(norm),
        "scales": dict(sorted(drop_outliers(scales).items())),
    }
    if out is not None:
        table = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
        table[scale_key(decoder)] = entry
        out.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    return entry, scales


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model-dir", type=Path, required=True, help="transformers-layout checkpoint"
    )
    parser.add_argument("--family-dir", type=Path, required=True, help="original checkpoint")
    parser.add_argument("--audio", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    )
    args = parser.parse_args()
    entry, _ = calibrate(args.model_dir, args.family_dir, args.audio, args.out)
    nulls = sum(value is None for value in entry["scales"].values())
    print(f"wrote {len(entry['scales'])} scales ({nulls} outliers) to {args.out}")


if __name__ == "__main__":
    main()
