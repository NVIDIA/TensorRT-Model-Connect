# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a wav2vec2 checkpoint.

Not used when building an engine. Calibrate each supported checkpoint and commit the
updated ``fp8_activation_scales.json``::

    python -m families.wav2vec2.calibrate_fp8_scales fetch --out clips
    python -m families.wav2vec2.calibrate_fp8_scales calibrate \
        --model-dir <original wav2vec2 checkpoint> --clips clips

``fetch`` downloads LibriSpeech validation clips (clean and other) as 16 kHz wav files.
``calibrate`` loads the model with Hugging Face transformers and runs the clips (normalised
the way the runtime normalises them) with forward pre-hooks that record the maximum absolute
input of every encoder projection; it stores ``max(abs(input)) / 448`` under the checkpoint
key (see ``quantization.scale_key``). ModelOpt ``FP8_DEFAULT_CFG`` records the same statistic
but cannot wrap this model (the weight-normalised positional convolution fails). ``fetch`` needs network access; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, scale_key

_DATASET = "openslr/librispeech_asr"
# Dataset revision the committed scales were calibrated with.
_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
_SPLITS = {"clean": "clean/validation/0000.parquet", "other": "other/validation/0000.parquet"}
_SAMPLE_RATE = 16000

_ATTENTION_STEM = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "out_proj": "o"}
_PROJECTION_NAME = re.compile(
    r"encoder\.layers\.(?P<layer>\d+)\."
    r"(?:attention\.(?P<proj>q_proj|k_proj|v_proj|out_proj)"
    r"|feed_forward\.(?P<ff>intermediate_dense|output_dense))$"
)


def weight_name(module_name: str) -> str | None:
    """Short name of a Hugging Face module path, or None when it is not a quantized projection."""
    match = _PROJECTION_NAME.search(module_name)
    if match is None:
        return None
    layer = match.group("layer")
    if match.group("proj"):
        return f"layer.{layer}.{_ATTENTION_STEM[match.group('proj')]}"
    return f"layer.{layer}." + ("fc1" if match.group("ff") == "intermediate_dense" else "fc2")


def fetch_clips(out: Path, per_split: int) -> None:
    """Download ``per_split`` clips from each split as 16 kHz wav files, each with a .txt transcript."""
    import io

    import pyarrow.parquet as parquet
    import soundfile
    from huggingface_hub import hf_hub_download

    out.mkdir(parents=True, exist_ok=True)
    for split, parquet_path in _SPLITS.items():
        local = hf_hub_download(
            _DATASET, parquet_path, repo_type="dataset", revision=_DATASET_REVISION
        )
        table = parquet.read_table(local).slice(0, per_split).to_pylist()
        for index, row in enumerate(table):
            samples, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != _SAMPLE_RATE:
                raise RuntimeError(f"{split} clip {index} is {rate} Hz, expected {_SAMPLE_RATE}")
            soundfile.write(out / f"{split}-{index:04d}.wav", samples, _SAMPLE_RATE)
            (out / f"{split}-{index:04d}.txt").write_text(row["text"], encoding="utf-8")
    print(f"wrote {len(list(out.glob('*.wav')))} clips to {out}")


def calibrate(model_dir: Path, clips: Path) -> None:
    """Record the input range of every projection over the clips and store the scales."""
    import soundfile
    import torch
    from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

    from . import config as config_module
    from .model import _load

    weights, shapes = _load(model_dir)
    key = scale_key(config_module.resolve(model_dir, shapes), weights)
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, dtype=torch.float32).cuda().eval()
    files = sorted(clips.glob("*.wav"))
    if not files:
        raise RuntimeError(f"no wav clips in {clips}")

    amax: dict[str, float] = {}

    def make_hook(short: str):
        def hook(_module, inputs):
            amax[short] = max(amax.get(short, 0.0), float(inputs[0].detach().abs().max()))

        return hook

    for name, module in model.named_modules():
        short = weight_name(name)
        if short is not None:
            module.register_forward_pre_hook(make_hook(short))
    with torch.no_grad():
        for path in files:
            samples, rate = soundfile.read(path, dtype="float32")
            if rate != _SAMPLE_RATE:
                raise RuntimeError(f"{path} is {rate} Hz, expected {_SAMPLE_RATE}")
            features = extractor(samples, sampling_rate=_SAMPLE_RATE, return_tensors="pt")
            model(features["input_values"].to("cuda"))
    scales = {name: value / FP8_E4M3_MAX for name, value in amax.items() if value > 0}
    layers = int(model.config.num_hidden_layers)
    expected = {f"layer.{i}.{s}" for i in range(layers) for s in ("q", "k", "v", "o", "fc1", "fc2")}
    if set(scales) != expected:
        raise RuntimeError(
            f"calibrated {len(scales)} of {len(expected)} projections; refusing a partial table"
        )

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--per-split", type=int, default=96)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--clips", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_clips(args.out, args.per_split)
    else:
        calibrate(args.model_dir, args.clips)


if __name__ == "__main__":
    main()
