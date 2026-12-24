# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a Granite Speech Plus model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.granite_speech_plus.calibrate_fp8_scales calibrate --model-dir <checkpoint>

The clips are the first ``--clips`` utterances of 1 to 4.16 s (the family's input length) of
the LibriSpeech ``clean`` validation split (``openslr/librispeech_asr``, file
``clean/validation/0000.parquet`` at revision ``71cacbfb7e2354c4226d01e70d77d5fca3d04ba1``),
padded with silence to 4.16 s; the family is evaluated on the test splits, so the two are
disjoint. Each clip is transcribed (the published transcription prompt, greedy, up to 96
tokens) by the FP32 checkpoint in Transformers, so the decoder sees the prompt, the audio
features and the generated tokens. ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) then gives ``input_quantizer.amax / 448`` of every
quantized decoder projection, stored under the model-config key (see
``quantization.scale_key``). A projection whose scale is more than ``OUTLIER_RATIO`` times the
median of its kind is stored as ``null`` and is not quantized. Calibration needs network
access and a GPU.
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
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    PREFIX,
    projections,
    scale_key,
)

DATASET = "openslr/librispeech_asr"
DATASET_FILE = "clean/validation/0000.parquet"
DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
MIN_SAMPLES, MAX_SAMPLES = 16000, 66560
_PROJECTION_NAME = re.compile(
    rf"^{re.escape(PREFIX)}\.\d+\.(?:{'|'.join(map(re.escape, LAYER_PROJECTIONS))})$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantized projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def read_clips(count: int) -> list:
    """The first ``count`` validation clips (float32 16 kHz) of 1 to 4.16 s, padded to 4.16 s."""
    import numpy as np
    import pyarrow.parquet as parquet
    import soundfile
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    clips = []
    for row in parquet.read_table(path).to_pylist():
        audio, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate == 16000 and MIN_SAMPLES <= len(audio) <= MAX_SAMPLES:
            clips.append(np.pad(np.asarray(audio, dtype=np.float32), (0, MAX_SAMPLES - len(audio))))
        if len(clips) == count:
            break
    return clips


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection by None.

    An outlier is a scale more than ``OUTLIER_RATIO`` times the median of its kind (the same
    projection in every layer).
    """
    marked: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        pattern = re.compile(rf"{re.escape(PREFIX)}\.\d+\.{re.escape(stem)}")
        kind = {name: v for name, v in scales.items() if pattern.fullmatch(name)}
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, clips: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import GraniteSpeechPlusForConditionalGeneration, GraniteSpeechProcessor

    processor = GraniteSpeechProcessor.from_pretrained(str(model_dir))
    model = GraniteSpeechPlusForConditionalGeneration.from_pretrained(
        str(model_dir), dtype=torch.float32, attn_implementation="eager"
    )
    model = model.cuda().eval()
    key = scale_key(model.config.to_dict())
    prompt = processor.apply_chat_template(
        [
            dict(
                role="user", content="<|audio|>can you transcribe the speech into a written format?"
            )
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = [
        processor(
            text=prompt, audio=torch.from_numpy(clip), sampling_rate=16000, return_tensors="pt"
        )
        for clip in read_clips(clips)
    ]

    def forward_loop(calibration_model) -> None:
        """Transcribe every calibration clip (prompt, audio and generated tokens)."""
        with torch.no_grad():
            for batch in inputs:
                calibration_model.generate(
                    **batch.to("cuda"), do_sample=False, max_new_tokens=96, use_cache=True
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
    # Every projection must be calibrated: a partial table would build a half-quantized
    # engine without any error.
    expected = set(projections(model.config.to_dict()))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))[:4]}")

    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(inputs)} clips to {path}")


def main() -> None:
    """Parse the command line and run the calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--clips", type=int, default=128)
    args = parser.parse_args()
    calibrate(args.model_dir, args.clips)


if __name__ == "__main__":
    main()
