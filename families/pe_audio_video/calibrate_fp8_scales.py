# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate FP8 activation scales for a PE audiovisual model config.

Not used when building an engine. Calibrate each supported model config and commit the
updated ``fp8_activation_scales.json``::

    python -m families.pe_audio_video.calibrate_fp8_scales fetch --out media
    python -m families.pe_audio_video.calibrate_fp8_scales calibrate \
        --model-dir <original PE-AV checkpoint> --media media

``fetch`` writes two-second 48 kHz mono clips (``calib.npy``): 24 random clips from each
of folds 1 to 4 of the ungated ESC-50 copy ``ashraq/esc50`` and the even-numbered
utterances of ``hf-internal-testing/librispeech_asr_dummy``, and 96 pairs of 336x336 RGB
frames (``frames_calib.npy``) from random images of the first shard of
``Multimodal-Fatima/COCO_captions_validation``. ESC-50 fold 5, the odd utterances and 96
other frame pairs are kept for evaluation (``eval.npy``, ``frames_eval.npy``).
``calibrate`` runs ModelOpt ``FP8_DEFAULT_CFG`` (max calibration) while the model embeds
96 items (clip ``i`` with frame pair ``i``) through ``get_audio_video_embeds``, and stores
``input_quantizer.amax / 448`` of every quantized projection under the model config key
(see ``quantization.scale_key``). A scale above 20 times the median of its kind is stored
as ``null`` and that projection stays unquantized. ``fetch`` needs network access and
``librosa``; ``calibrate`` needs a GPU.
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
    OUTLIER_RATIO,
    STACKS,
    projections,
    scale_key,
)

SAMPLE_RATE = 48000
SAMPLES = 96000
IMAGE_SIZE = 336
ITEMS = 96
_ESC50 = "ashraq/esc50"
_LIBRISPEECH = "hf-internal-testing/librispeech_asr_dummy"
_COCO = "Multimodal-Fatima/COCO_captions_validation"
# The media path runs the audio and video towers through ``audio_video_encoder.embedder``;
# they are tied to the ``audio_model`` and ``video_model`` weights the engines read.
_ALIASES = (
    ("audio_video_encoder.embedder.audio_encoder.", "audio_model.audio_encoder."),
    ("audio_video_encoder.embedder.video_encoder.", "video_model.video_encoder."),
)
_PROJECTION_NAME = re.compile(
    "^(?:"
    + "|".join(
        re.escape(prefix) + r"\.\d+\.(?:" + "|".join(re.escape(s) for s in stems) + ")"
        for prefix, stems in STACKS
    )
    + ")$"
)


def projection_name(module_name: str) -> str | None:
    """Checkpoint name of an HF module path, or None when it is not a quantizable projection."""
    for source, target in _ALIASES:
        if module_name.startswith(source):
            module_name = target + module_name[len(source) :]
    return module_name if _PROJECTION_NAME.match(module_name) else None


def projection_kind(name: str) -> str:
    """The stack prefix and projection stem of a checkpoint name, without the layer index."""
    return re.sub(r"\.\d+\.", ".", name, count=1)


def clip(audio: np.ndarray, start: int | None = None) -> np.ndarray:
    """A two-second clip: the center (or ``start``) of ``audio``, zero padded when shorter."""
    if len(audio) < SAMPLES:
        audio = np.pad(audio, (0, SAMPLES - len(audio)))
    offset = (len(audio) - SAMPLES) // 2 if start is None else start
    return np.clip(audio[offset : offset + SAMPLES], -1, 1).astype(np.float32)


def fetch_media(out: Path) -> None:
    """Write the calibration and evaluation clips and frame pairs."""
    import librosa
    import pyarrow.parquet as pq
    import soundfile
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    def decode(data: bytes) -> np.ndarray:
        audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return librosa.resample(audio.mean(1), orig_sr=rate, target_sr=SAMPLE_RATE)

    def shards(repo: str) -> list[str]:
        files = HfApi().list_repo_files(repo, repo_type="dataset")
        return sorted(f for f in files if f.endswith(".parquet"))

    def rows(repo: str, files: list[str]) -> list[dict]:
        result = []
        for shard in files:
            path = hf_hub_download(repo, shard, repo_type="dataset")
            result.extend(pq.read_table(path).to_pylist())
        return result

    out.mkdir(parents=True, exist_ok=True)
    calib, evaluation = [], []
    folds: dict[int, list[dict]] = {}
    for row in rows(_ESC50, shards(_ESC50)):
        folds.setdefault(row["fold"], []).append(row)
    generator = np.random.default_rng(0)
    for fold, items in sorted(folds.items()):
        order = generator.permutation(len(items))
        for index in order[: 100 if fold == 5 else 24]:
            sound = clip(decode(items[index]["audio"]["bytes"]))
            (evaluation if fold == 5 else calib).append(sound)
    for index, row in enumerate(rows(_LIBRISPEECH, shards(_LIBRISPEECH))):
        speech = clip(decode(row["audio"]["bytes"]), start=0)
        (calib if index % 2 == 0 else evaluation).append(speech)
    np.save(out / "calib.npy", np.stack(calib))
    np.save(out / "eval.npy", np.stack(evaluation))
    images = rows(_COCO, shards(_COCO)[:1])
    frames = []
    for index in np.random.default_rng(1).permutation(len(images))[: 4 * ITEMS]:
        image = Image.open(io.BytesIO(images[index]["image"]["bytes"])).convert("RGB")
        frames.append(np.asarray(image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)))
    frames = np.stack(frames).reshape(2 * ITEMS, 2, IMAGE_SIZE, IMAGE_SIZE, 3)
    np.save(out / "frames_calib.npy", frames[:ITEMS])
    np.save(out / "frames_eval.npy", frames[ITEMS:])
    print(f"wrote {len(calib)} + {len(evaluation)} clips and {ITEMS} + {ITEMS} frame pairs")


def _fp8_config(mtq) -> dict:
    """``FP8_DEFAULT_CFG`` with the media projections switched on explicitly."""
    config = copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    for prefix, _ in STACKS:
        for kind in ("input_quantizer", "weight_quantizer"):
            pattern = "*" + ".".join(prefix.split(".")[-2:]) + f".*.{kind}"
            if isinstance(config["quant_cfg"], list):
                config["quant_cfg"].append({"quantizer_name": pattern, "enable": True})
            else:
                config["quant_cfg"][pattern] = {"enable": True}
    return config


def mark_outliers(scales: dict[str, float]) -> dict[str, float | None]:
    """Replace scales above ``OUTLIER_RATIO`` x the median of their kind by None."""
    kinds: dict[str, list[float]] = {}
    for name, value in scales.items():
        kinds.setdefault(projection_kind(name), []).append(value)
    medians = {kind: statistics.median(values) for kind, values in kinds.items()}
    return {
        name: None if value > OUTLIER_RATIO * medians[projection_kind(name)] else value
        for name, value in scales.items()
    }


def load_model(model_dir: Path):
    """The fp32 PyTorch model; every parameter and buffer comes from the checkpoint."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, PeAudioVideoModel
    from transformers.initialization import no_init_weights

    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    with no_init_weights():
        model = PeAudioVideoModel(config)
    model.tie_weights()
    model = model.float()
    weights = load_file(str(model_dir / "model.safetensors"), device="cpu")
    groups: dict[int, list[str]] = {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        groups.setdefault(id(parameter), []).append(name)
    state = {}
    for names in groups.values():
        sources = [name for name in names if name in weights]
        if not sources:
            raise ValueError(f"checkpoint has no tensor for {names}")
        state.update({name: weights[sources[0]] for name in names})
    for name in model.state_dict().keys() - state.keys():
        if name not in weights:
            raise ValueError(f"checkpoint is missing {name}")
        state[name] = weights[name]
    model.load_state_dict(state, strict=True)
    return model.to(torch.float32).cuda().eval()


def calibrate(model_dir: Path, media: Path) -> None:
    """Run ModelOpt FP8 calibration and store the activation scales under the config key."""
    import modelopt.torch.quantization as mtq
    import torch
    from transformers import PeAudioVideoConfig, PeAudioVideoProcessor

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = PeAudioVideoConfig.from_pretrained(str(model_dir), local_files_only=True).to_dict()
    key = scale_key(config)
    audio = np.load(media / "calib.npy")
    frames = np.load(media / "frames_calib.npy")
    processor = PeAudioVideoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = load_model(model_dir)

    def forward_loop(calibration_model) -> None:
        """Embed every calibration item once."""
        with torch.no_grad():
            for index in range(ITEMS):
                sound = processor.feature_extractor(
                    audio[index % len(audio)], sampling_rate=SAMPLE_RATE, return_tensors="pt"
                )
                video = processor.video_processor(
                    videos=frames[index % len(frames)], return_tensors="pt"
                )
                calibration_model.get_audio_video_embeds(
                    input_values=sound["input_values"].cuda(),
                    padding_mask=sound["padding_mask"].cuda(),
                    pixel_values_videos=video["pixel_values_videos"].cuda(),
                )

    model = mtq.quantize(model, _fp8_config(mtq), forward_loop)
    scales: dict[str, float] = {}
    for name, module in model.named_modules():
        internal = projection_name(name)
        if internal is None or not hasattr(module, "input_quantizer"):
            continue
        amax = module.input_quantizer.amax
        if amax is not None and float(amax) > 0:
            # A tied tower can appear under two module paths; keep the larger range.
            scales[internal] = max(scales.get(internal, 0.0), float(amax) / FP8_E4M3_MAX)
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
    run.add_argument("--media", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_media(args.out)
    else:
        calibrate(args.model_dir, args.media)


if __name__ == "__main__":
    main()
