# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate SEW-D FP8 activation scales.

Not used when building an engine. Calibrate a checkpoint once and commit the updated
``fp8_activation_scales.json``::

    python -m families.sew_d.calibrate_fp8_scales fetch --out clips
    python -m families.sew_d.calibrate_fp8_scales calibrate --model-dir <checkpoint> --clips clips

``fetch`` writes LibriSpeech validation clips (clean and other) as 16 kHz wav files, plus
a few clips of about 60 s made by joining them, so the scales also cover the longest
input the engine accepts. ``calibrate`` runs every clip through the Transformers fp32
model (normalized the way the runtime normalizes it) with forward pre-hooks that record
the largest absolute input of each quantized projection, and stores
``max(abs(input)) / 448``. q, k and v read the same hidden states, so they share one
scale (recorded at ``value_proj``, which never sees the relative embeddings). ``fetch``
needs network access; ``calibrate`` needs a GPU.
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
_LONG_SECONDS = 59.5
_PROJECTION = re.compile(
    r"encoder\.encoder\.layer\.(?P<layer>\d+)\."
    r"(?P<module>attention\.self\.value_proj|attention\.output\.dense"
    r"|intermediate\.dense|output\.dense)$"
)
_SHORT = {
    "attention.self.value_proj": ("q", "k", "v"),
    "attention.output.dense": ("o",),
    "intermediate.dense": ("fc1",),
    "output.dense": ("fc2",),
}


def short_names(module_name: str) -> tuple[str, ...]:
    """Short names fed by a Transformers module, or () when it is not hooked."""
    match = _PROJECTION.search(module_name)
    if match is None:
        return ()
    return tuple(f"layer.{match.group('layer')}.{stem}" for stem in _SHORT[match.group("module")])


def fetch_clips(out: Path, per_split: int, long_clips: int) -> None:
    """Write ``per_split`` clips of each split and ``long_clips`` joined clips of about 60 s."""
    import io

    import numpy as np
    import pyarrow.parquet as parquet
    import soundfile
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for split, parquet_path in _SPLITS.items():
        local = hf_hub_download(
            _DATASET, parquet_path, repo_type="dataset", revision=_DATASET_REVISION
        )
        for index, row in enumerate(parquet.read_table(local).slice(0, per_split).to_pylist()):
            samples, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != _SAMPLE_RATE:
                raise RuntimeError(f"{split} clip {index} is {rate} Hz, expected {_SAMPLE_RATE}")
            path = out / f"{split}-{index:04d}.wav"
            soundfile.write(path, samples, _SAMPLE_RATE)
            written.append(samples)
    budget = int(_LONG_SECONDS * _SAMPLE_RATE)
    parts, total, made = [], 0, 0
    for samples in written:
        if made == long_clips:
            break
        if total + len(samples) > budget:
            soundfile.write(out / f"long-{made:02d}.wav", np.concatenate(parts), _SAMPLE_RATE)
            parts, total, made = [], 0, made + 1
        parts.append(samples)
        total += len(samples)
    print(f"wrote {len(list(out.glob('*.wav')))} clips to {out}")


def calibrate(model_dir: Path, clips: Path) -> None:
    """Record the input range of every quantized projection over the clips; store the scales."""
    import soundfile
    import torch
    from transformers import AutoProcessor, SEWDForCTC

    from .model import _load_weights

    key = scale_key(_load_weights(model_dir))
    processor = AutoProcessor.from_pretrained(model_dir)
    model = SEWDForCTC.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()
    files = sorted(clips.glob("*.wav"))
    if not files:
        raise RuntimeError(f"no wav clips in {clips}")

    amax: dict[str, float] = {}

    def make_hook(names: tuple[str, ...]):
        def hook(_module, inputs):
            value = float(inputs[0].detach().abs().max())
            for name in names:
                amax[name] = max(amax.get(name, 0.0), value)

        return hook

    for name, module in model.named_modules():
        names = short_names(name)
        if names:
            module.register_forward_pre_hook(make_hook(names))
    with torch.no_grad():
        for path in files:
            samples, rate = soundfile.read(path, dtype="float32")
            if rate != _SAMPLE_RATE:
                raise RuntimeError(f"{path} is {rate} Hz, expected {_SAMPLE_RATE}")
            values = processor(samples, sampling_rate=_SAMPLE_RATE, return_tensors="pt")
            model(values.input_values.cuda())
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    if set(scales) != set(projection_names()):
        raise RuntimeError(
            f"calibrated {len(scales)} of {len(projection_names())} projections; "
            "refusing a partial table"
        )
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main(argv=None) -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--per-split", type=int, default=96)
    fetch.add_argument("--long-clips", type=int, default=4)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--clips", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch_clips(args.out, args.per_split, args.long_clips)
    else:
        calibrate(args.model_dir, args.clips)


if __name__ == "__main__":
    main()
