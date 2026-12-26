# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a PE-Audio model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.pe_audio.calibrate_fp8_scales fetch --out clips
    python -m families.pe_audio.calibrate_fp8_scales calibrate \
        --model-dir <original PE-Audio checkpoint> --clips clips

``fetch`` writes two-second 48 kHz mono clips (``calib.npy``): 24 random clips from each
of folds 1 to 4 of the ungated ESC-50 copy ``ashraq/esc50`` (environmental sounds) and the
even-numbered utterances of ``hf-internal-testing/librispeech_asr_dummy`` (speech). Fold 5
and the odd utterances are kept for evaluation (``eval.npy``). ``calibrate`` runs ModelOpt
``FP8_DEFAULT_CFG`` (max calibration) while the model embeds every calibration clip, and
stores ``input_quantizer.amax / 448`` of every quantized projection under the model config
key (see ``quantization.scale_key``). A scale above 20 times the median of its kind is
stored as ``null`` and that projection stays unquantized. ``fetch`` needs network access
and ``librosa``; ``calibrate`` needs a GPU.
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import re
import statistics
from pathlib import Path

import numpy as np

from .quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    LAYER_PREFIX,
    LAYER_PROJECTIONS,
    OUTLIER_RATIO,
    projections,
    scale_key,
)

SAMPLE_RATE = 48000
SAMPLES = 96000
_ESC50 = "ashraq/esc50"
_LIBRISPEECH = "hf-internal-testing/librispeech_asr_dummy"
_PROJECTION_NAME = re.compile(
    r"^"
    + re.escape(LAYER_PREFIX)
    + r"\.\d+\.(?:"
    + "|".join(re.escape(stem) for stem in LAYER_PROJECTIONS)
    + r")$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantizable projection."""
    return module_name if _PROJECTION_NAME.match(module_name) else None


def clip(audio: np.ndarray, start: int | None = None) -> np.ndarray:
    """A two-second clip: the center (or ``start``) of ``audio``, zero padded when shorter."""
    if len(audio) < SAMPLES:
        audio = np.pad(audio, (0, SAMPLES - len(audio)))
    offset = (len(audio) - SAMPLES) // 2 if start is None else start
    return np.clip(audio[offset : offset + SAMPLES], -1, 1).astype(np.float32)


def fetch_clips(out: Path) -> None:
    """Write the calibration and evaluation clips as ``[clips, 96000]`` float32 arrays."""
    import librosa
    import pyarrow.parquet as pq
    import soundfile
    from huggingface_hub import HfApi, hf_hub_download

    def decode(data: bytes) -> np.ndarray:
        audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return librosa.resample(audio.mean(1), orig_sr=rate, target_sr=SAMPLE_RATE)

    def rows(repo: str) -> list[dict]:
        shards = sorted(
            f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")
        )
        result = []
        for shard in shards:
            path = hf_hub_download(repo, shard, repo_type="dataset")
            result.extend(pq.read_table(path).to_pylist())
        return result

    out.mkdir(parents=True, exist_ok=True)
    calib, evaluation = [], []
    folds: dict[int, list[dict]] = {}
    for row in rows(_ESC50):
        folds.setdefault(row["fold"], []).append(row)
    generator = np.random.default_rng(0)
    for fold, items in sorted(folds.items()):
        order = generator.permutation(len(items))
        for index in order[: 100 if fold == 5 else 24]:
            sound = clip(decode(items[index]["audio"]["bytes"]))
            (evaluation if fold == 5 else calib).append(sound)
    for index, row in enumerate(rows(_LIBRISPEECH)):
        speech = clip(decode(row["audio"]["bytes"]), start=0)
        (calib if index % 2 == 0 else evaluation).append(speech)
    np.save(out / "calib.npy", np.stack(calib))
    np.save(out / "eval.npy", np.stack(evaluation))
    print(f"wrote {len(calib)} calibration and {len(evaluation)} evaluation clips to {out}")


def _fp8_config(mtq) -> dict:
    """``FP8_DEFAULT_CFG`` with the transformer projections switched on explicitly."""
    config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for kind in ("input_quantizer", "weight_quantizer"):
        pattern = f"*{LAYER_PREFIX}.*.{kind}"
        if isinstance(config["quant_cfg"], list):
            config["quant_cfg"].append({"quantizer_name": pattern, "enable": True})
        else:
            config["quant_cfg"][pattern] = {"enable": True}
    return config


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace scales above ``OUTLIER_RATIO`` x the median of their kind (stem) by None."""
    result: dict[str, float | None] = dict(scales)
    for stem in LAYER_PROJECTIONS:
        kind = {name: value for name, value in scales.items() if name.endswith(f".{stem}")}
        if not kind:
            continue
        median = statistics.median(kind.values())
        for name, value in kind.items():
            if value > OUTLIER_RATIO * median:
                result[name] = None
    return result


def calibrate(model_dir: Path, clips: Path) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import PeAudioConfig, PeAudioFeatureExtractor, PeAudioFrameLevelModel

    config = PeAudioConfig.from_pretrained(str(model_dir)).to_dict()["audio_config"]
    key = scale_key(config)
    audio = np.load(clips / "calib.npy")
    extractor = PeAudioFeatureExtractor.from_pretrained(str(model_dir))
    model = PeAudioFrameLevelModel.from_pretrained(str(model_dir), dtype=torch.float32)
    model = model.cuda().eval()

    def forward_loop(calibration_model) -> None:
        """Embed every calibration clip once."""
        with torch.no_grad():
            for sound in audio:
                inputs = extractor(sound, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                calibration_model.get_audio_embeds(**{k: v.cuda() for k, v in inputs.items()})

    model = mtq.quantize(model, _fp8_config(mtq), forward_loop)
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
    expected = set(projections(config))
    if set(scales) != expected:
        raise RuntimeError(
            f"calibration missed {len(expected - set(scales))} projections "
            f"(first: {sorted(expected - set(scales))[:3]})"
        )
    table_scales = mark_outliers(scales)
    outliers = sorted(name for name, value in table_scales.items() if value is None)
    print(f"outlier projections stored as null ({len(outliers)}): {outliers}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    table[key] = dict(sorted(table_scales.items()))
    path.write_text(json.dumps(dict(sorted(table.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(table_scales)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and run the fetch or calibrate command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch")
    fetch.add_argument("--out", type=Path, required=True)
    run = commands.add_parser("calibrate")
    run.add_argument("--model-dir", type=Path, required=True)
    run.add_argument("--clips", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_clips(args.out)
    else:
        calibrate(args.model_dir, args.clips)


if __name__ == "__main__":
    main()
