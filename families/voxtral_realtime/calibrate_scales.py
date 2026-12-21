# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the static FP8 activation scales of the Voxtral Realtime language model.

Not used when building an engine. Calibrate each supported checkpoint and
commit the updated ``fp8_activation_scales.json``::

    python -m families.voxtral_realtime.calibrate_scales --model-dir <checkpoint> --samples <jsonl>

Each JSONL line holds ``audio`` (a 16 kHz mono WAV path). The original checkpoint
runs in PyTorch (float32). For each recording it first transcribes greedily, then
runs one teacher-forced pass over the delayed transcription prompt and the
transcript tokens (the decoder input rows of the native runtime) under ModelOpt
``FP8_DEFAULT_CFG`` (max calibration; the audio tower, the projector, the
delay-conditioning projections and the head stay disabled). The file stores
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

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, NORM, PROJECTIONS, STEMS


OUTLIER_RATIO = 20.0
UNQUANTIZED = ("*audio_tower*", "*multi_modal_projector*", "*ada_rms_norm*", "*lm_head*")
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


def read_wav(path):
    """16 kHz mono 16-bit PCM WAV as float32 in [-1, 1)."""
    import wave

    import numpy as np

    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) != (1, 16000, 2):
            raise ValueError(f"{path} must be 16 kHz mono 16-bit PCM")
        pcm = stream.readframes(stream.getnframes())
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def calibrate(model_dir: Path, samples: list[dict], out: Path | None = None) -> tuple[dict, dict]:
    """Run ModelOpt FP8 calibration; return the stored entry (outliers as None) and the raw scales."""
    import ml_dtypes  # noqa: F401  (lets safetensors read BF16 tensors as NumPy arrays)
    import modelopt.torch.quantization as mtq
    from safetensors import safe_open
    import torch
    from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

    from .quantization import final_norm_head, scale_key

    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(model_dir)
    model = (
        VoxtralRealtimeForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="eager"
        )
        .cuda()
        .eval()
    )
    rows_per_frame = config["audio_length_per_tok"]
    requests = []
    with torch.no_grad():
        for sample in samples:
            inputs = processor(read_wav(sample["audio"]), sampling_rate=16000, return_tensors="pt")
            inputs = {
                key: value.cuda() if torch.is_tensor(value) else value
                for key, value in inputs.items()
            }
            output = model.generate(**inputs, do_sample=False)
            # The decoder input rows: the prompt, then every generated token but the last.
            ids = output[:, :-1]
            features = inputs["input_features"][..., : ids.shape[1] * rows_per_frame]
            requests.append((ids, features, inputs.get("num_delay_tokens")))

    def forward_loop(calibration_model) -> None:
        with torch.no_grad():
            for ids, features, delay in requests:
                calibration_model(input_ids=ids, input_features=features, num_delay_tokens=delay)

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
    expected = config["text_config"]["num_hidden_layers"] * len(PROJECTIONS)
    if len(scales) != expected:
        raise RuntimeError(f"calibrated {len(scales)} projections, expected {expected}")
    with safe_open(model_dir / "model.safetensors", framework="np") as weights:
        norm = weights.get_tensor(NORM)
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
    parser.add_argument("--samples", type=Path, required=True, help="JSONL with audio (WAV path)")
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
