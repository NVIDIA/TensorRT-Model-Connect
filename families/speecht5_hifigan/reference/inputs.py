# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SpeechT5 HiFi-GAN vocoder inputs: 64x80 log-mel spectrograms extracted from pinned
LibriSpeech test-clean utterances using SpeechT5FeatureExtractor."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path


def main() -> int:
    import datasets
    import numpy as np
    import soundfile
    from transformers import SpeechT5FeatureExtractor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    dataset = datasets.load_dataset(
        "openslr/librispeech_asr", "clean", split="test",
        revision="71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
    )
    dataset = dataset.cast_column("audio", datasets.Audio(decode=False))
    extractor = SpeechT5FeatureExtractor()
    records = []
    for index, row in enumerate(dataset):
        if len(records) >= arguments.count:
            break
        waveform, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != 16000 or waveform.ndim != 1:
            continue
        features = extractor(audio_target=waveform, sampling_rate=16000, return_tensors="np").input_values
        if features.shape[1] < 64:
            continue
        mel = np.ascontiguousarray(features[0, :64, :80], dtype="<f4")
        path = arguments.output / f"mel-{index:05d}.f32"
        path.write_bytes(mel.tobytes())
        records.append({
            "id": f"librispeech-mel/{index}",
            "cluster": f"librispeech-mel/{index}",
            "request": {"spectrogram_path": str(path), "frames": 64, "mel_bins": 80},
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
