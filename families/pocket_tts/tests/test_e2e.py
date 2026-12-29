# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build

from ..support import TOKENIZER_ID, TOKENIZER_REVISION
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
FAMILY = "pocket_tts"
# One manifest per precision; they share the checkpoint, its pinned revision and the tokenizer.
MANIFESTS = {
    manifest["precision"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
MANIFEST = MANIFESTS["fp32"]
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
MODEL_NAMES = {manifest["name"] for manifest in MANIFESTS.values()}
# GB300 with TensorRT 11.5, two prompts: healthy relative L2 <= 5.27e-4.
# Removing Mimi layer scales gave 1.07–1.20. Context 251 and erf GELU
# stayed below the waveform limit, so test_graphs.py tests those directly.
RELATIVE_L2_MAX = 0.005
REFERENCE_MIN_RMS = 0.01


def _values(config, option):
    return {
        item.strip()
        for raw in config.getoption(option) or ()
        for item in raw.split(",")
        if item.strip()
    }


def _selected_cases(config, precision=None):
    models, cases = _values(config, "--e2e-model"), _values(config, "--e2e-testcase")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(
            line
            for raw in Path(selection_file).read_text(encoding="utf-8").splitlines()
            if (line := raw.strip()) and not line.startswith("#")
        )
    own_model = bool(models & {FAMILY, *MODEL_NAMES, *CASES})
    selected = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or models & {FAMILY, manifest["name"], name})
        and (not cases or name in cases)
    ]
    if not selected and (own_model or (not models and cases & CASES.keys())):
        raise pytest.UsageError(
            "No Pocket TTS E2E case matches the combined model and testcase selection"
        )
    if precision is not None:
        selected = [name for name in selected if CASES[name][0]["precision"] == precision]
    if not models and not cases:
        selected = [
            pytest.param(case, marks=pytest.mark.skip(reason="select Pocket TTS E2E explicitly"))
            for case in selected
        ]
    return selected


def pytest_generate_tests(metafunc):
    if "case_name" in metafunc.fixturenames:
        precision = getattr(metafunc.function, "trtmc_variant", (None,))[0]
        metafunc.parametrize("case_name", _selected_cases(metafunc.config, precision))


def _checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def _staged_tokenizer_cache(root):
    assets = os.environ.get("TRTMC_POCKET_TTS_MODEL_DIR")
    if assets is None:
        return None

    (tokenizer,) = MANIFEST["external_files"]
    name = tokenizer["path"]
    expected_url = (
        f"https://huggingface.co/{TOKENIZER_ID}/resolve/{TOKENIZER_REVISION}/tokenizer.model"
    )
    if name != "tokenizer.model" or tokenizer["url"] != expected_url:
        raise ValueError("Pocket TTS external_files must stage the pinned tokenizer")
    staged = Path(assets).resolve() / name
    if not staged.is_file():
        raise FileNotFoundError(f"Pocket TTS staged tokenizer is missing: {staged}")
    # Both consumers address the same pinned revision through the Hub's local cache.
    cache = root / "tokenizer-hub"
    snapshot = (
        cache / f"models--{TOKENIZER_ID.replace('/', '--')}" / "snapshots" / TOKENIZER_REVISION
    )
    snapshot.mkdir(parents=True)
    (snapshot / name).symlink_to(staged)
    return cache


def _wav(path, samples):
    encoded = np.rint(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(encoded.tobytes())


def waveform_error(native, reference):
    assert native.ndim == reference.ndim == 1
    assert native.shape == reference.shape and native.size > 0
    assert native.size % 1920 == 0
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    baseline = reference.astype(np.float64)
    energy = np.linalg.norm(baseline)
    assert energy / np.sqrt(reference.size) >= REFERENCE_MIN_RMS
    return float(np.linalg.norm(native - baseline) / energy)


@pytest.fixture(scope="module")
def built_bundle(tmp_path_factory):
    """Build each manifest's bundle once per module, on first use."""
    from huggingface_hub import constants

    root = tmp_path_factory.mktemp("pocket-tts")
    model = _checkpoint()
    tokenizer_cache = _staged_tokenizer_cache(root)
    bundles = {}

    def get(manifest):
        if manifest["name"] not in bundles:
            bundle = root / manifest["bundle"]
            with evidence_stage("build"), pytest.MonkeyPatch.context() as patch:
                if tokenizer_cache is not None:
                    patch.setattr(constants, "HF_HUB_CACHE", str(tokenizer_cache))
                build(
                    BuildRequest(
                        model_dir=model,
                        output_path=bundle,
                        family=FAMILY,
                        task=manifest["task"],
                        precision=manifest["precision"],
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            bundles[manifest["name"]] = bundle
        return model, bundles[manifest["name"]], tokenizer_cache

    return get


def _run_checked(command, *, env=None):
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"{Path(command[0]).name} exited with status {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )


def _run_reference(model, prompt_file, reference_file, tokenizer_cache=None):
    reference_python = os.environ.get("TRTMC_POCKET_TTS_REFERENCE_PYTHON", sys.executable)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if tokenizer_cache is not None:
        env["HF_HUB_CACHE"] = str(tokenizer_cache)
    _run_checked(
        [reference_python, ROOT / "reference.py", model, prompt_file, reference_file],
        env=env,
    )


def _log_mel(samples):
    """80-band log-mel spectrogram (dB) of 24 kHz PCM: 1024-point Hann frames, hop 256."""
    size, hop, bands, rate = 1024, 256, 80, 24000

    def mel(hz):
        return 2595 * np.log10(1 + hz / 700)

    edges = 700 * (10 ** (np.linspace(0, mel(rate / 2), bands + 2) / 2595) - 1)
    bins = np.floor((size + 1) * edges / rate).astype(int)
    filters = np.zeros((bands, size // 2 + 1))
    for band in range(bands):
        left, center, right = bins[band : band + 3]
        filters[band, left:center] = (np.arange(left, center) - left) / max(center - left, 1)
        filters[band, center:right] = (right - np.arange(center, right)) / max(right - center, 1)
    samples = np.pad(samples.astype(np.float64), (0, max(size - samples.size, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(samples, size)[::hop] * np.hanning(size)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
    return 10 * np.log10(np.maximum(power @ filters.T, 1e-10))


def speech_distance(native, reference):
    """Mean absolute log-mel distance in dB over the common length, and the frame difference.

    fp16 rounding changes each autoregressive step slightly, so the native speech drifts in
    phase and timing from the FP32 reference while saying the same words; the waveform
    itself is not comparable, its spectrum is.
    """
    assert native.ndim == reference.ndim == 1 and native.size > 0
    assert native.size % 1920 == 0
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    assert np.sqrt(np.mean(np.square(reference, dtype=np.float64))) >= REFERENCE_MIN_RMS
    common = min(native.size, reference.size)
    distance = np.abs(_log_mel(native[:common]) - _log_mel(reference[:common])).mean()
    return float(distance), abs(native.size - reference.size) // 1920


def _synthesize(case_name, tmp_path, built_bundle):
    manifest, case = CASES[case_name]
    assert (manifest["hf_id"], manifest["hf_revision"]) == (
        MANIFEST["hf_id"],
        MANIFEST["hf_revision"],
    )
    model, bundle, tokenizer_cache = built_bundle(manifest)
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["inputs"]["text"], encoding="utf-8")
    actual_prompt = prompt_file.read_text(encoding="utf-8")
    record_evidence(
        "inputs", {"prompt": actual_prompt, "prompt_file": prompt_file, "voice": "alba"}
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime)).resolve()
    with evidence_stage("reference"):
        reference_file = tmp_path / "reference.npy"
        _run_reference(model, prompt_file, reference_file, tokenizer_cache)
        reference = np.load(reference_file, allow_pickle=False)
    with evidence_stage("native"):
        native_file = tmp_path / "native.f32"
        _run_checked(
            [native_build / "test_pocket_tts_sdk_cpp", bundle, runtime, prompt_file, native_file]
        )
        native = np.fromfile(native_file, dtype="<f4")
        native_wav, reference_wav = tmp_path / "native.wav", tmp_path / "reference.wav"
        _wav(native_wav, native)
        _wav(reference_wav, reference)
        for stage, samples, path in (
            ("native", native, native_wav),
            ("reference", reference, reference_wav),
        ):
            record_evidence(
                stage,
                {
                    "text": f"24 kHz mono PCM · {samples.size} samples",
                    "audio": path,
                    "sample_rate": 24000,
                },
            )
    return case, native, reference, native_wav, reference_wav


def _record_checks(native_wav, reference_wav, checks):
    record_evidence(
        "reference_comparison",
        {
            "label": "Pocket TTS PCM",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_wav,
            "reference": reference_wav,
            "checks": [
                {**check, "scope": "independent_reference", "operator": "<="} for check in checks
            ],
        },
    )


@covers_variant(precision="fp32")
def test_independent_reference_e2e(case_name, tmp_path, built_bundle):
    record_evidence("thresholds", {"max_relative_l2": RELATIVE_L2_MAX})
    _, native, reference, native_wav, reference_wav = _synthesize(case_name, tmp_path, built_bundle)
    with evidence_stage("native"):
        relative_l2 = waveform_error(native, reference)
        _record_checks(
            native_wav,
            reference_wav,
            [
                {
                    "name": "relative_l2",
                    "label": "Relative L2 waveform error",
                    "actual": relative_l2,
                    "expected": RELATIVE_L2_MAX,
                    "passed": relative_l2 <= RELATIVE_L2_MAX,
                }
            ],
        )
        assert relative_l2 <= RELATIVE_L2_MAX


@covers_variant(precision="fp16")
def test_fp16_independent_reference_e2e(case_name, tmp_path, built_bundle):
    case = CASES[case_name][1]
    limits = {name: case[name] for name in ("max_log_mel_db", "max_frame_difference")}
    record_evidence("thresholds", limits)
    _, native, reference, native_wav, reference_wav = _synthesize(case_name, tmp_path, built_bundle)
    with evidence_stage("native"):
        distance, frames = speech_distance(native, reference)
        _record_checks(
            native_wav,
            reference_wav,
            [
                {
                    "name": "log_mel_db",
                    "label": "Mean log-mel distance (dB)",
                    "actual": distance,
                    "expected": limits["max_log_mel_db"],
                    "passed": distance <= limits["max_log_mel_db"],
                },
                {
                    "name": "frame_difference",
                    "label": "Audio frame count difference",
                    "actual": frames,
                    "expected": limits["max_frame_difference"],
                    "passed": frames <= limits["max_frame_difference"],
                },
            ],
        )
        assert distance <= limits["max_log_mel_db"]
        assert frames <= limits["max_frame_difference"]
