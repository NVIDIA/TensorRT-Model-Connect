# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Developer tool: calibrate the FP8 activation scales of the voice isolator.

Not used when building an engine. Run once per checkpoint and commit the updated
``fp8_activation_scales.json``::

    python -m families.voice_isolator.calibrate_fp8_scales \
        --model-dir <inworld/voice-isolator snapshot>

It reads LibriSpeech clean validation speech (``openslr/librispeech_asr``, pinned
revision; the test split stays held out for evaluation), resamples it to 48 kHz and
builds 8-second noisy mixtures (two utterances, peak 0.3, white noise or another
utterance as babble, at 0, 5 and 10 dB SNR). The official PyTorch network (the family's
validation reference) runs every mixture in float32, and the input of every quantized
projection (``quantization.projection_names``) records its largest absolute value (max
calibration, the ModelOpt ``FP8_DEFAULT_CFG`` algorithm). The stored scale is
``amax / 448``. A projection that sees no data is an error. It needs a GPU, network access
or a filled Hugging Face cache, ``pyarrow`` and ``soundfile``.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

from .quantization import ACTIVATION_SCALES_FILENAME, FP8_E4M3_MAX, projection_names, scale_key

DATASET = "openslr/librispeech_asr"
DATASET_REVISION = "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1"
DATASET_FILE = "clean/validation/0000.parquet"
SAMPLE_RATE = 48000
SAMPLES = 384000
SNR_DB = (0.0, 5.0, 10.0)


def resample(values, source_rate: int, rate: int = SAMPLE_RATE) -> np.ndarray:
    """Linear-interpolation resampling to ``rate``."""
    values = np.asarray(values, dtype=np.float64)
    times = np.arange(int(len(values) * rate / source_rate)) * (source_rate / rate)
    return np.interp(times, np.arange(len(values)), values).astype(np.float32)


def mixtures(utterances: list[np.ndarray], count: int, seed: int = 1) -> list[np.ndarray]:
    """``count`` noisy 8-second mixtures; mixture ``i`` uses utterances ``3i`` to ``3i + 2``."""
    if len(utterances) < 3 * count:
        raise ValueError(f"need {3 * count} utterances, got {len(utterances)}")
    rng = np.random.default_rng(seed)
    result = []
    for i in range(count):
        speech = np.concatenate(utterances[3 * i : 3 * i + 2])[:SAMPLES]
        speech = np.pad(speech, (0, SAMPLES - len(speech)))
        speech = 0.3 * speech / max(float(np.max(np.abs(speech))), 1e-6)
        if i % 2:
            noise = utterances[3 * i + 2][:SAMPLES]
            noise = np.pad(noise, (0, SAMPLES - len(noise)))
        else:
            noise = rng.standard_normal(SAMPLES)
        power = np.mean(speech**2) / max(float(np.mean(noise**2)), 1e-12)
        noise = noise * np.sqrt(power / 10 ** (SNR_DB[i % len(SNR_DB)] / 10))
        result.append(np.clip(speech + noise, -1, 1).astype(np.float32))
    return result


def load_utterances(count: int) -> list[np.ndarray]:
    """``count`` validation utterances spread over the parquet file, at 48 kHz."""
    import pyarrow.parquet as pq
    import soundfile
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION)
    rows = pq.read_table(path, columns=["audio"]).column("audio").to_pylist()
    step = max(1, len(rows) // count)
    utterances = []
    for row in rows[::step][:count]:
        values, rate = soundfile.read(io.BytesIO(row["bytes"]), dtype="float64")
        utterances.append(resample(values, rate))
    return utterances


def calibrate(model_dir: Path, count: int) -> None:
    """Measure the projection input ranges and store ``amax / 448`` under the checkpoint key."""
    import torch
    from inworld.voice_isolation.model import VoiceIsolatorConfig, VoiceIsolatorNetwork
    from safetensors.torch import load_file

    from .model import _load_checkpoint

    checkpoint = Path(model_dir) / "denoiser.safetensors"
    config, weights = _load_checkpoint(checkpoint)
    key, names = scale_key(config, weights), projection_names(config)
    network = VoiceIsolatorNetwork(VoiceIsolatorConfig.from_dict(config)).eval()
    network.load_state_dict(load_file(checkpoint), strict=True)
    network = network.cuda()
    modules = dict(network.named_modules())
    amax = {name: 0.0 for name in names}

    def record(name):
        def hook(_module, inputs):
            amax[name] = max(amax[name], float(inputs[0].detach().abs().max()))

        return hook

    handles = [modules[name].register_forward_pre_hook(record(name)) for name in names]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        for audio in mixtures(load_utterances(3 * count), count):
            network(torch.from_numpy(audio[None]).cuda())
    for handle in handles:
        handle.remove()
    missing = sorted(name for name, value in amax.items() if not value > 0)
    if missing:
        raise RuntimeError(f"calibration saw no data for {missing}")
    path = Path(__file__).parent / ACTIVATION_SCALES_FILENAME
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    stored[key] = {name: amax[name] / FP8_E4M3_MAX for name in sorted(amax)}
    path.write_text(json.dumps(dict(sorted(stored.items())), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(amax)} scales for {key!r} to {path}")


def main() -> None:
    """Parse the command line and calibrate."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--mixtures", type=int, default=64)
    args = parser.parse_args()
    calibrate(args.model_dir, args.mixtures)


if __name__ == "__main__":
    main()
