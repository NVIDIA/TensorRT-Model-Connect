# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate UniSpeech FP8 activation scales.

Not used when building an engine. Calibrate a checkpoint once and commit the updated
``fp8_activation_scales.json``::

    python -m families.unispeech.calibrate_fp8_scales fetch --out clips
    python -m families.unispeech.calibrate_fp8_scales calibrate --model-dir <checkpoint> --clips clips

``fetch`` writes LibriSpeech validation clips (clean and other) of at most 30 s as
16 kHz wav files. ``calibrate`` cuts each clip into up to four 2 s windows (the
engine's largest input), runs every window through the Transformers fp32 encoder
(normalized by its feature extractor, as the runtime normalizes it) with forward
pre-hooks that record the largest absolute input of each quantized projection, and
stores ``max(abs(input)) / 448``. ``fetch`` needs network access; ``calibrate``
needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projection_names, scale_key

_DATASET = "openslr/librispeech_asr"
# Dataset revision the committed scales were calibrated with.
_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
_SPLITS = {"clean": "clean/validation/0000.parquet", "other": "other/validation/0000.parquet"}
_SAMPLE_RATE = 16000
_MAX_SECONDS = 30.0
_WINDOWS_PER_CLIP = 4
_PROJECTION = re.compile(r"encoder\.layers\.(?P<layer>\d+)\.(?P<module>[a-z_.]+)$")
_SHORT = {
    "attention.q_proj": "q",
    "attention.k_proj": "k",
    "attention.v_proj": "v",
    "attention.out_proj": "o",
    "feed_forward.intermediate_dense": "fc1",
    "feed_forward.output_dense": "fc2",
}


def short_name(module_name: str) -> str | None:
    """Short name fed by a Transformers module, or None when it is not hooked."""
    match = _PROJECTION.search(module_name)
    if match is None or match.group("module") not in _SHORT:
        return None
    return f"layer.{match.group('layer')}.{_SHORT[match.group('module')]}"


def windows(samples, size: int, limit: int = _WINDOWS_PER_CLIP) -> list:
    """Up to ``limit`` consecutive windows of ``size`` samples; a shorter clip is one window."""
    full = [samples[start : start + size] for start in range(0, len(samples) - size + 1, size)][
        :limit
    ]
    return full or [samples[:size]]


def fetch_clips(out: Path, per_split: int) -> None:
    """Write the first ``per_split`` clips of each split that last at most 30 s."""
    import io

    import pyarrow.parquet as parquet
    import soundfile
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    for split, parquet_path in _SPLITS.items():
        local = hf_hub_download(
            _DATASET, parquet_path, repo_type="dataset", revision=_DATASET_REVISION
        )
        for index, row in enumerate(parquet.read_table(local).slice(0, per_split).to_pylist()):
            samples, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != _SAMPLE_RATE:
                raise RuntimeError(f"{split} clip {index} is {rate} Hz, expected {_SAMPLE_RATE}")
            if len(samples) <= _MAX_SECONDS * _SAMPLE_RATE:
                soundfile.write(
                    out / f"{split}-{index:04d}.wav", samples, _SAMPLE_RATE, subtype="PCM_16"
                )
    print(f"wrote {len(list(out.glob('*.wav')))} clips to {out}")


def calibrate(model_dir: Path, clips: Path) -> None:
    """Record the input range of every quantized projection over the clips; store the scales."""
    import soundfile
    import torch
    from transformers import UniSpeechForPreTraining, Wav2Vec2FeatureExtractor

    from .model import LAYERS, MAX_SAMPLES, load_weights

    key = scale_key(load_weights(model_dir), LAYERS)
    names = projection_names(LAYERS)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = UniSpeechForPreTraining.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()
    files = sorted(clips.glob("*.wav"))
    if not files:
        raise RuntimeError(f"no wav clips in {clips}")

    amax: dict[str, float] = {}

    def make_hook(name: str):
        def hook(_module, inputs):
            amax[name] = max(amax.get(name, 0.0), float(inputs[0].detach().abs().max()))

        return hook

    for module_name, module in model.named_modules():
        name = short_name(module_name)
        if name is not None:
            module.register_forward_pre_hook(make_hook(name))
    with torch.no_grad():
        for path in files:
            samples, rate = soundfile.read(path, dtype="float32")
            if rate != _SAMPLE_RATE:
                raise RuntimeError(f"{path} is {rate} Hz, expected {_SAMPLE_RATE}")
            for window in windows(samples, MAX_SAMPLES):
                values = extractor(window, sampling_rate=_SAMPLE_RATE, return_tensors="pt")
                model.unispeech(values.input_values.cuda())
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    if set(scales) != set(names):
        raise RuntimeError(
            f"calibrated {len(scales)} of {len(names)} projections; refusing a partial table"
        )
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = {name: scales[name] for name in names}
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main(argv=None) -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--per-split", type=int, default=96)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--clips", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch_clips(args.out, args.per_split)
    else:
        calibrate(args.model_dir, args.clips)


if __name__ == "__main__":
    main()
