# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of a Speech2Text checkpoint.

Not used when building an engine. Run it once per model and commit the updated
``fp8_activation_scales.json``::

    python -m families.speech_to_text.calibrate_fp8_scales --model-dir <checkpoint>

It reads the first ``--per-split`` clips (at most 29.5 s) of the LibriSpeech validation
splits ``clean`` and ``other`` (``openslr/librispeech_asr``, pinned revision; the test splits
stay free for evaluation) and transcribes each one with the checkpoint in PyTorch
(transformers, float32, the checkpoint's five-beam search), so the decoder and the
cross-attention see decode-time activations. A forward pre-hook records ``max(abs(input))``
of every quantized projection; the stored scale is that maximum / 448 (the ModelOpt ``max``
statistic). Needs network access, a GPU, ``transformers``, ``soundfile`` and
``sentencepiece``.

A projection whose input scale is more than 20 times the median of the same projection kind
has a massive activation and is stored as ``null``: the build leaves it float32 on purpose.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import statistics
from pathlib import Path

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    module_names,
    projection_name,
    scale_key,
)

_DATASET = "openslr/librispeech_asr"
_DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
_SPLITS = ("clean/validation/0000.parquet", "other/validation/0000.parquet")
_SAMPLE_RATE = 16000
_MAX_SECONDS = 29.5
_OUTLIER_RATIO = 20.0
_KIND = re.compile(r"\.layers\.\d+\.")


def split_outlier_scales(scales: dict[str, float]) -> tuple[dict[str, float | None], list[str]]:
    """Replace a scale above 20x the median of its projection kind by ``None``.

    The kind is the name without the layer index (``model.encoder.fc2``). Returns the table
    and the sorted names of the projections left float32.
    """
    by_kind: dict[str, list[float]] = {}
    for name, value in scales.items():
        by_kind.setdefault(_KIND.sub(".", name), []).append(value)
    median = {kind: statistics.median(values) for kind, values in by_kind.items()}
    table: dict[str, float | None] = {}
    for name, value in scales.items():
        table[name] = None if value > _OUTLIER_RATIO * median[_KIND.sub(".", name)] else value
    return table, sorted(name for name, value in table.items() if value is None)


def calibration_clips(per_split: int) -> list:
    """Float32 waveforms of the first ``per_split`` clips of each validation split."""
    import pyarrow.parquet as pq
    import soundfile
    from huggingface_hub import hf_hub_download

    clips = []
    for split in _SPLITS:
        path = hf_hub_download(_DATASET, split, repo_type="dataset", revision=_DATASET_REVISION)
        for row in pq.read_table(path, columns=["audio"]).slice(0, per_split).to_pylist():
            samples, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if rate != _SAMPLE_RATE:
                raise RuntimeError(f"{split} has a {rate} Hz clip, expected {_SAMPLE_RATE}")
            if len(samples) <= _MAX_SECONDS * _SAMPLE_RATE:
                clips.append(samples)
    return clips


def calibrate(model_dir: Path, per_split: int) -> None:
    """Record the projection input maxima and store the scales under the model-config key."""
    import torch
    from transformers import Speech2TextForConditionalGeneration, Speech2TextProcessor

    from .config import checkpoint_config, read_json
    from .model import _load_weights

    model_dir = Path(model_dir)
    config = checkpoint_config(read_json(model_dir / "config.json"))
    key = scale_key(config, _load_weights(model_dir, config))
    processor = Speech2TextProcessor.from_pretrained(model_dir)
    model = Speech2TextForConditionalGeneration.from_pretrained(
        model_dir, attn_implementation="eager"
    )
    model = model.cuda().eval()
    torch.backends.cuda.matmul.allow_tf32 = False

    amax: dict[str, float] = {}

    def hook(name):
        def record(module, inputs):
            amax[name] = max(amax.get(name, 0.0), float(inputs[0].detach().abs().max()))

        return record

    for module_name, module in model.named_modules():
        name = projection_name(module_name)
        if name is not None and isinstance(module, torch.nn.Linear):
            module.register_forward_pre_hook(hook(name))
    with torch.inference_mode():
        for samples in calibration_clips(per_split):
            features = processor(samples, sampling_rate=_SAMPLE_RATE, return_tensors="pt")
            model.generate(
                features.input_features.cuda(), attention_mask=features.attention_mask.cuda()
            )

    names = module_names(config)
    if set(amax) != set(names) or not all(value > 0 for value in amax.values()):
        raise RuntimeError(f"calibrated {len(amax)} projections, expected {len(names)}")
    table, excluded = split_outlier_scales(
        {name: value / FP8_E4M3_MAX for name, value in amax.items()}
    )
    for name in excluded:
        print(f"leaving {name} float32: massive activation")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = {name: table[name] for name in names}
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table) - len(excluded)} scales ({len(excluded)} null) for {key!r} to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=96)
    args = parser.parse_args(argv)
    calibrate(args.model_dir, args.per_split)


if __name__ == "__main__":
    main()
