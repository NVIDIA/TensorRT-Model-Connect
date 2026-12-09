# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned UnivNet spectral-feature to waveform parity through the native Task SDK."""

import json
import os
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "univnet"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((TEST_ROOT / "manifests" / "univnet-dev.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _filters(values):
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def _selected_cases(config):
    models = _filters(config.getoption("--e2e-model"))
    testcases = _filters(config.getoption("--e2e-testcase"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            row
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (row := line.strip()) and not row.startswith("#")
        )
    active = bool(models or testcases)
    model_names = {FAMILY, MANIFEST["name"]}
    selected = [
        name
        for name in CASES
        if (not models or models & (model_names | {name})) and (not testcases or name in testcases)
    ]
    if models & (model_names | CASES.keys()) and not selected:
        raise pytest.UsageError("UnivNet selection matches no declared testcase")
    if testcases and not models and not selected:
        selected = list(CASES)
    return active, selected


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    active, selected = _selected_cases(metafunc.config)
    if not active:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="select the UnivNet E2E explicitly"))
            for name in selected
        ]
    metafunc.parametrize(
        "case_name", selected, ids=list(CASES) if len(selected) == len(CASES) else None
    )


def _required_path(name):
    setting = os.environ.get(name)
    if not setting or not Path(setting).exists():
        pytest.fail(f"selected UnivNet E2E requires an existing {name}")
    return Path(setting)


def _model_dir():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )


def _prepare_speech(model_dir, audio_file, frames, offset):
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    from transformers import UnivNetFeatureExtractor

    rate, pcm = wavfile.read(audio_file)
    assert rate == 16000 and pcm.dtype == np.int16 and pcm.ndim == 1
    extractor = UnivNetFeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    assert extractor.sampling_rate == 24000 and extractor.hop_length == 256
    pcm_24k = resample_poly(pcm.astype(np.float32) / 32768.0, 3, 2)
    clip = pcm_24k[offset : offset + frames * extractor.hop_length]
    assert clip.shape == (frames * 256,)
    mel = extractor(
        clip,
        sampling_rate=24000,
        padding=False,
        truncation=False,
        return_noise=False,
        return_tensors="np",
    )["input_features"][0]
    assert mel.shape == (frames, 100) and np.isfinite(mel).all()
    return clip, np.ascontiguousarray(mel, dtype="<f4")


def _noise(frames, seed):
    import numpy as np

    raw = np.random.RandomState(seed).randint(0, 2**32, (frames, 32, 2), dtype=np.uint32)
    uniforms = (raw.astype(np.float64) + 0.5) / 2**32
    radius = np.sqrt(-2.0 * np.log(uniforms[:, :, 0]))
    angle = 2.0 * np.pi * uniforms[:, :, 1]
    pairs = radius[:, :, None] * np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    return pairs.reshape(frames, 64).astype(np.float32)


def _reference(model_dir, input_path, seed):
    import numpy as np
    import torch
    from transformers import UnivNetModel

    mel = np.load(input_path, allow_pickle=False)
    model, info = UnivNetModel.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=False, output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"]
    with torch.inference_mode():
        waveform = model(
            input_features=torch.from_numpy(mel),
            noise_sequence=torch.from_numpy(_noise(len(mel), seed)),
        ).waveforms
    assert waveform.shape == (1, mel.shape[0] * 256)
    return waveform[0].numpy()


def _run_json(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.mark.gpu
def test_e2e(case_name, tmp_path, request):
    import numpy as np
    from scipy.io import wavfile

    requested = _filters(request.config.getoption("--e2e-testcase"))
    if requested and case_name not in requested:
        collected = {
            value.get("name") if isinstance(value, dict) else value
            for item in request.session.items
            if getattr(item, "callspec", None)
            and fnmatchcase(item.originalname or "", "test_*e2e")
            and item.path != Path(__file__)
            for value in (item.callspec.params.get("case_name"), item.callspec.params.get("case"))
            if isinstance(value, str)
            or (isinstance(value, dict) and isinstance(value.get("name"), str))
        }
        if requested.isdisjoint(collected):
            pytest.fail("UnivNet E2E selector matches no collected testcase")
        pytest.skip("selected a different testcase")
    case = CASES[case_name]
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    model_dir = _model_dir()
    frames = case.get("max_sequence_length", MANIFEST["max_sequence_length"])
    offset = case.get("audio_offset_samples", 0)
    clip, mel = _prepare_speech(model_dir, TEST_ROOT / "data" / case["audio"], frames, offset)
    input_path = tmp_path / "exact-input-log-mel.npy"
    np.save(input_path, mel, allow_pickle=False)
    source_path = tmp_path / "source-of-log-mel.wav"
    wavfile.write(source_path, 24000, clip)
    seed = 913
    record_evidence(
        "inputs",
        {
            "log_mel": input_path,
            "source_audio": source_path,
            "frames": frames,
            "seed": seed,
        },
    )

    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=MANIFEST["family"],
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            max_sequence_length=frames,
        )
    )
    native_path = tmp_path / "native.wav"
    info = _run_json(
        [
            str(binary),
            FAMILY,
            "vocode",
            str(bundle),
            str(input_path),
            "--runtime-root",
            str(runtime_root),
            "--output",
            str(native_path),
            "--seed",
            str(seed),
        ]
    )
    rate, native = wavfile.read(native_path)
    reference = _reference(model_dir, input_path, seed)
    reference_path = tmp_path / "reference.wav"
    wavfile.write(reference_path, rate, reference)
    record_evidence("native", {"waveform": native_path})
    record_evidence("reference", {"waveform": reference_path})

    assert info == {"samples": frames * 256, "sample_rate": 24000, "channels": 1}
    assert rate == 24000 and native.dtype == np.float32
    assert native.shape == reference.shape == (frames * 256,)
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    residual = native.astype(np.float64) - reference
    max_error = float(np.max(np.abs(residual)))
    signal = float(np.linalg.norm(reference.astype(np.float64)))
    assert signal / np.sqrt(reference.size) > 1 / 256, "Reference speech must be audible"
    error = float(np.linalg.norm(residual))
    snr = float(20 * np.log10(signal / max(error, 1e-30)))
    limit = case["max_abs_error"]
    floor = case["min_snr_db"]
    print(f"native vs reference: max_abs_error={max_error:.8g}, snr_db={snr:.5f}")
    record_evidence(
        "reference_comparison",
        {
            "label": "Seeded UnivNet PCM parity",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "max_abs_error",
                    "label": "Maximum absolute PCM error",
                    "scope": "independent_reference",
                    "actual": max_error,
                    "operator": "<=",
                    "expected": limit,
                    "passed": max_error <= limit,
                },
                {
                    "name": "snr_db",
                    "label": "Signal-to-noise ratio (dB)",
                    "scope": "independent_reference",
                    "actual": snr,
                    "operator": ">=",
                    "expected": floor,
                    "passed": snr >= floor,
                },
            ],
        },
    )
    # Three GB300 FP32 builds and runs (CUDA 13.5, TensorRT 11.5.0.63) at
    # 4, 256, and 1024 frames gave 5.27e-7 to 1.41e-4 peak error and
    # 82.23 to 110.11 dB SNR across 1,024 to 262,144 samples per profile.
    # Three defective builds (reversed LVC taps, dropped LVC bias, zero
    # reflection padding) gave 0.029 to 0.869 peak error and -4.01 to 12.64 dB.
    assert max_error <= limit
    assert snr >= floor
