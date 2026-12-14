# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Higgs Audio v2 Tokenizer codebook inputs: 8x50 int32 codes encoded from 2-second
LibriSpeech test-clean utterances resampled to 24 kHz using HiggsAudioV2TokenizerModel.encode."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path


def main() -> int:
    import datasets
    import numpy as np
    import soundfile
    import torch
    from scipy.signal import resample_poly
    from transformers import HiggsAudioV2TokenizerModel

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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HiggsAudioV2TokenizerModel.from_pretrained(
        "eustlb/higgs-audio-v2-tokenizer", revision="0e3a9177c2991016b8e5e17d23aa474ee665bef2",
        dtype=torch.float32,
    ).eval().to(device)
    records = []
    for index, row in enumerate(dataset):
        if len(records) >= arguments.count:
            break
        waveform, rate = soundfile.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
        if rate != 16000 or waveform.ndim != 1 or len(waveform) < 32000:
            continue
        wav24 = resample_poly(waveform[:32000], 3, 2).astype(np.float32)
        with torch.no_grad():
            codes = model.encode(
                torch.from_numpy(wav24)[None, None].to(device), return_dict=True
            ).audio_codes
        arr = np.ascontiguousarray(codes[0, :8, :50].cpu().numpy(), dtype="<i4")
        path = arguments.output / f"codes-{index:05d}.i32"
        path.write_bytes(arr.tobytes())
        records.append({
            "id": f"higgs-codes/{index}",
            "cluster": f"higgs-codes/{index}",
            "request": {"codes_path": str(path), "codebooks": int(arr.shape[0]), "frames": int(arr.shape[1])},
        })
    print(json.dumps(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
