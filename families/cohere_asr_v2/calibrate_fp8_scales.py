# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a Cohere ASR v2 model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.cohere_asr_v2.calibrate_fp8_scales calibrate \
        --model-dir <original checkpoint>

The clips are the first ``--clips`` utterances of at most 30 s of the LibriSpeech ``clean``
validation split (``openslr/librispeech_asr``, file ``clean/validation/0000.parquet`` at revision
``71cacbfb7e2354c4226d01e70d77d5fca3d04ba1``); the family is evaluated on the test splits, so the
two are disjoint. Each clip is transcribed (English, verbatim, greedy) by
``CohereAsrV2ForConditionalGeneration`` in float32, so the decoder projections see the inputs of
real decode steps. ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) then gives
``input_quantizer.amax / 448`` of every quantized projection, stored under the model-config key
(see ``quantization.scale_key``) with the checkpoint names the TensorRT builder uses. A
projection whose scale is more than ``OUTLIER_RATIO`` times the median of its kind is stored as
``null`` and is not quantized. Calibration needs network access and a GPU.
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
    DECODER_PREFIX,
    DECODER_PROJECTIONS,
    ENCODER_PREFIX,
    ENCODER_PROJECTIONS,
    FP8_E4M3_MAX,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

DATASET = "openslr/librispeech_asr"
DATASET_FILE = "clean/validation/0000.parquet"
DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
MAX_SAMPLES = 480000

# Transformers module path -> checkpoint name (the reverse of the Transformers weight renaming).
_RENAMES = (
    (
        re.compile(r"^model\.encoder\.layers\.(\d+)\.(feed_forward[12]\.(?:gate|up|down)_proj)$"),
        ENCODER_PREFIX + r".\1.\2",
    ),
    (
        re.compile(r"^model\.encoder\.layers\.(\d+)\.self_attn\.([qkv])_proj$"),
        ENCODER_PREFIX + r".\1.self_attn.linear_\2",
    ),
    (
        re.compile(r"^model\.encoder\.layers\.(\d+)\.self_attn\.o_proj$"),
        ENCODER_PREFIX + r".\1.self_attn.linear_out",
    ),
    (
        re.compile(r"^model\.encoder\.layers\.(\d+)\.conv\.(pointwise_conv[12])$"),
        ENCODER_PREFIX + r".\1.conv.\2",
    ),
    (
        re.compile(r"^model\.decoder\.layers\.(\d+)\.self_attn\.([qkvo]_proj)$"),
        DECODER_PREFIX + r".\1.self_attention.\2",
    ),
    (
        re.compile(r"^model\.decoder\.layers\.(\d+)\.encoder_attn\.([qkvo]_proj)$"),
        DECODER_PREFIX + r".\1.cross_attention.\2",
    ),
    (
        re.compile(r"^model\.decoder\.layers\.(\d+)\.mlp\.((?:gate|up|down)_proj)$"),
        DECODER_PREFIX + r".\1.ffn.\2",
    ),
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of a Transformers module path, or None when it is not quantized."""
    for pattern, replacement in _RENAMES:
        if pattern.match(module_name):
            return pattern.sub(replacement, module_name)
    return None


def read_clips(count: int) -> list:
    """The first ``count`` validation clips (float32 16 kHz) of at most ``MAX_SAMPLES``."""
    import numpy as np
    import pyarrow.parquet as parquet
    import soundfile
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    clips = []
    for row in parquet.read_table(path).to_pylist():
        audio, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate == 16000 and len(audio) <= MAX_SAMPLES:
            clips.append(np.asarray(audio, dtype=np.float32))
        if len(clips) == count:
            break
    return clips


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace the scale of every outlier projection by None.

    An outlier is a scale more than ``OUTLIER_RATIO`` times the median of its kind (the same
    projection in every block).
    """
    marked: dict[str, float | None] = dict(scales)
    kinds = [(ENCODER_PREFIX, stem) for stem in ENCODER_PROJECTIONS]
    kinds += [(DECODER_PREFIX, stem) for stem in DECODER_PROJECTIONS]
    for prefix, stem in kinds:
        pattern = re.compile(rf"{re.escape(prefix)}\.\d+\.{re.escape(stem)}")
        kind = {name: v for name, v in scales.items() if pattern.fullmatch(name)}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                marked[name] = None
    return marked


def calibrate(model_dir: Path, clips: int) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import CohereAsrV2ForConditionalGeneration, CohereAsrV2Processor

    from .config import load_checkpoint_spec

    spec, _, _ = load_checkpoint_spec(Path(model_dir))
    key = scale_key(spec)
    processor = CohereAsrV2Processor.from_pretrained(str(model_dir))
    requests = [
        processor.apply_transcription_request(
            audio=clip, language="en", transcript_mode="verbatim", sampling_rate=16000
        )
        for clip in read_clips(clips)
    ]
    model = (
        CohereAsrV2ForConditionalGeneration.from_pretrained(
            str(model_dir), dtype=torch.float32, attn_implementation="sdpa"
        )
        .cuda()
        .eval()
    )

    def forward_loop(calibration_model) -> None:
        """Transcribe every calibration clip, so the decoder sees real decode steps."""
        with torch.no_grad():
            for request in requests:
                inputs = {k: v.to("cuda") for k, v in request.items() if k != "audio_chunk_index"}
                calibration_model.generate(
                    **inputs, do_sample=False, num_beams=1, max_new_tokens=400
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
    expected = set(projections(spec))
    if set(scales) != expected:
        raise RuntimeError(f"calibration missed {sorted(expected - set(scales))[:4]}")

    marked = mark_outliers(scales)
    outliers = sorted(name for name, value in marked.items() if value is None)
    print(f"outliers left unquantized (> {OUTLIER_RATIO}x median of their kind): {outliers}")

    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(marked.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(marked)} entries for {key!r} from {len(requests)} clips to {path}")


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
