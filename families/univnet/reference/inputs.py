# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UnivNet vocoder inputs: 256x100 log-mel spectrograms streamed from pinned LibriSpeech test-clean."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import tempfile

FRAMES = 256
MEL_BINS = 100
HOP_LENGTH = 256
TARGET_RATE = 24000
DATASET_REPO = "openslr/librispeech_asr"
DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
MODEL_REPO = "dg845/univnet-dev"
MODEL_REVISION = "fbfdd9ac17e7708deb785156e18131e7aee10ee3"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(data)
    tmp.replace(path)


def main() -> int:
    import datasets
    import numpy as np
    import soundfile
    from huggingface_hub import constants, hf_hub_download
    from scipy.signal import resample_poly
    from transformers import UnivNetFeatureExtractor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)

    # Download only the pinned test-clean parquet shard (never the 30 GB training splits).
    shard = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        filename="clean/test/0000.parquet",
        local_files_only=constants.HF_HUB_OFFLINE,
    )
    dataset = datasets.load_dataset("parquet", data_files={"test": shard}, split="test")
    dataset = dataset.cast_column("audio", datasets.Audio(decode=False))
    extractor = UnivNetFeatureExtractor.from_pretrained(
        MODEL_REPO, revision=MODEL_REVISION, local_files_only=constants.HF_HUB_OFFLINE
    )
    min_samples = FRAMES * HOP_LENGTH
    records = []
    for index, row in enumerate(dataset):
        if len(records) >= arguments.count:
            break
        audio = row["audio"]
        raw_bytes = audio.get("bytes")
        if raw_bytes is not None:
            waveform, rate = soundfile.read(io.BytesIO(raw_bytes), dtype="float32")
        else:
            waveform, rate = soundfile.read(audio["path"], dtype="float32")
        if rate != 16000 or waveform.ndim != 1:
            continue
        pcm_24k = resample_poly(waveform, 3, 2).astype(np.float32)
        if pcm_24k.shape[0] < min_samples:
            continue
        clip = pcm_24k[:min_samples]
        mel = extractor(
            clip,
            sampling_rate=TARGET_RATE,
            padding=False,
            truncation=False,
            return_noise=False,
            return_tensors="np",
        )["input_features"][0]
        if mel.shape != (FRAMES, MEL_BINS) or not np.isfinite(mel).all():
            continue
        arr = np.ascontiguousarray(mel, dtype="<f4")
        path = arguments.output / f"univnet-mel-{index:05d}.f32"
        _atomic_write_bytes(path, arr.tobytes())
        records.append({
            "id": f"librispeech-univnet/{index}",
            "cluster": f"librispeech-univnet/{index}",
            "request": {
                "spectrogram_path": str(path),
                "frames": FRAMES,
                "mel_bins": MEL_BINS,
                "seed": 42 + len(records),
            },
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
