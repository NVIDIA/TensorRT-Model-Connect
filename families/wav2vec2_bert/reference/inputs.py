# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Wav2Vec2-BERT spectral inputs: 99x160 features extracted from 2-second LibriSpeech
test-clean utterances using SeamlessM4TFeatureExtractor."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path


def main() -> int:
    import datasets
    import numpy as np
    import soundfile
    from transformers import SeamlessM4TFeatureExtractor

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
    extractor = SeamlessM4TFeatureExtractor.from_pretrained(
        "facebook/w2v-bert-2.0", revision="da985ba0987f70aaeb84a80f2851cfac8c697a7b"
    )
    records = []
    for index, row in enumerate(dataset):
        if len(records) >= arguments.count:
            break
        waveform, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != 16000 or waveform.ndim != 1 or len(waveform) < 32000:
            continue
        feats = extractor(waveform[:32000], sampling_rate=16000, return_tensors="np").input_features
        if feats.shape[1] < 99:
            continue
        arr = np.ascontiguousarray(feats[0, :99, :160], dtype="<f4")
        path = arguments.output / f"spectral-{index:05d}.f32"
        path.write_bytes(arr.tobytes())
        records.append({
            "id": f"w2v-bert-spectral/{index}",
            "cluster": f"w2v-bert-spectral/{index}",
            "request": {"spectrogram_path": str(path), "frames": 99, "mel_bins": 160},
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
