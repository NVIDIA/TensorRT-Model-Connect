# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
FAMILY = "xcodec2"
TASKS = frozenset({"audio_codebook_tokens_to_audio"})
CASES = {
    entry["name"]: (manifest, entry) for manifest in MANIFESTS for entry in manifest["testcases"]
}


def _selected(config, case_name):
    models = {name.strip() for spec in config.getoption("--e2e-model") for name in spec.split(",")}
    manifest_file = config.getoption("--e2e-models-file")
    if manifest_file:
        models.update(Path(manifest_file).read_text(encoding="utf-8").splitlines())
    cases = {
        name.strip() for spec in config.getoption("--e2e-testcase") for name in spec.split(",")
    }
    manifest = CASES[case_name][0]["name"]
    return (not models or bool(models & {FAMILY, manifest, case_name})) and (
        case_name in cases or not cases and bool(models)
    )


def _snapshot(env, repo_id, revision, files):
    override = os.environ.get(env)
    if override:
        return Path(override)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(repo_id, revision=revision, allow_patterns=files, local_files_only=True)
    )


@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select xcodec2 with an explicit E2E selector")

    import soundfile
    import torch
    from transformers import Xcodec2FeatureExtractor, Xcodec2Model

    manifest, case = CASES[case_name]
    frames = manifest["max_sequence_length"]
    reference_pin = manifest["hf_dependencies"][0]
    with evidence_stage("setup"):
        original = _snapshot(
            "TRTMC_XCODEC2_MODEL_DIR",
            manifest["hf_id"],
            manifest["hf_revision"],
            ["config.json", "model.safetensors", "test.flac"],
        )
        reference_dir = _snapshot(
            "TRTMC_XCODEC2_REFERENCE_DIR",
            reference_pin["repo_id"],
            reference_pin["revision"],
            ["config.json", "model.safetensors", "preprocessor_config.json"],
        )
        record_evidence(
            "checkpoint",
            {
                "hf_id": manifest["hf_id"],
                "hf_revision": manifest["hf_revision"],
                "precision": manifest["precision"],
                "reference": reference_pin,
            },
        )
        speech, rate = soundfile.read(original / "test.flac", dtype="float32")
        assert speech.ndim == 1 and rate == 16000
        record_evidence("inputs", {"waveform": speech, "sample_rate": rate, "fixture": "test.flac"})
        record_evidence(
            "thresholds",
            {
                "max_abs_error": case["max_abs_error"],
                "min_snr_db": case["min_snr_db"],
            },
        )
        runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
        qualifier = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_xcodec2_sdk_cpp"
        assert qualifier.is_file()
        assert (runtime / "libtrtmc_model_xcodec2.so").is_file()

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                original,
                bundle,
                FAMILY,
                manifest["task"],
                manifest["precision"],
                max_sequence_length=frames,
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )

    with evidence_stage("reference"):
        reference = Xcodec2Model.from_pretrained(
            reference_dir,
            attn_implementation="eager",
            dtype=torch.float32,
        ).eval()
        processor = Xcodec2FeatureExtractor.from_pretrained(reference_dir)
        examples = []
        for gain in (1.0, 0.25):
            inputs = processor(audio=speech * gain, sampling_rate=rate, return_tensors="pt")
            # Use the native PyTorch CPU kernels for the anti-aliasing filters.
            # The AArch64 oneDNN JIT can fail on these grouped convolutions.
            with torch.inference_mode(), torch.backends.mkldnn.flags(enabled=False):
                codes = reference.encode(**inputs).audio_codes
                expected = reference.decode(codes).audio_values.numpy().reshape(-1)
            assert codes.shape == (1, 1, frames) and expected.shape == (frames * 320,)
            codes = codes.numpy().astype("<i4")
            examples.append((gain, codes, expected))
            record_evidence("reference", {"gain": gain, "waveform": expected, "codes": codes})
        assert not np.array_equal(examples[0][1], examples[1][1])
        del reference

    arrays = []
    with evidence_stage("native"):
        for index, (gain, codes, expected) in enumerate(examples):
            code_file = tmp_path / f"codes-{index}.i32"
            wave_file = tmp_path / f"native-{index}.f32"
            code_file.write_bytes(codes.tobytes())
            argv = [
                str(qualifier),
                str(bundle),
                str(runtime),
                str(code_file),
                str(wave_file),
                str(frames),
                "1",
            ]
            record_evidence("command", argv)
            result = subprocess.run(argv, check=True, capture_output=True, text=True, timeout=120)
            metadata = json.loads(result.stdout.splitlines()[-1])
            assert metadata == {"samples": frames * 320, "rate": rate, "channels": 1}
            actual = np.fromfile(wave_file, dtype="<f4")
            record_evidence("native", {"gain": gain, "waveform": actual, "metadata": metadata})
            arrays.append((gain, actual, expected))

    with evidence_stage("compare"):
        measures = []
        for gain, actual, expected in arrays:
            assert actual.shape == expected.shape and np.isfinite(actual).all()
            signal = expected.astype(np.float64)
            error = actual - signal
            peak_error = float(np.abs(error).max())
            noise = float(np.dot(error, error))
            snr = float(10 * np.log10(np.dot(signal, signal) / noise)) if noise else float("inf")
            measure = {"gain": gain, "max_abs_error": peak_error, "snr_db": snr}
            measures.append(measure)
            record_evidence("comparison", measure)
            assert peak_error <= case["max_abs_error"]
            assert snr >= case["min_snr_db"]
        record_evidence("compare", measures)

    with evidence_stage("invalid_inputs"):
        invalid = tmp_path / "invalid.i32"
        output = tmp_path / "invalid.f32"
        for rejected_codes, length, books, reason in (
            (np.full(frames, 65536, dtype="<i4"), frames, 1, "outside"),
            (np.zeros(frames - 1, dtype="<i4"), frames - 1, 1, "compiled frame count"),
            (np.zeros(frames * 2, dtype="<i4"), frames, 2, "one codebook"),
        ):
            invalid.write_bytes(rejected_codes.tobytes())
            result = subprocess.run(
                [
                    str(qualifier),
                    str(bundle),
                    str(runtime),
                    str(invalid),
                    str(output),
                    str(length),
                    str(books),
                ],
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert result.returncode == 1 and reason in result.stderr
            assert not output.exists()
