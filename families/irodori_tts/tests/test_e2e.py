# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end validation for Irodori-TTS v5 Small against an independent PyTorch reference.

The FP32 bundle must match the FP32 reference waveform (relative L2). A 16-bit bundle follows
a slightly different sampling path, so its waveform drifts in phase while it sounds the same: a
case with ``max_log_spectrum_distance`` compares log power spectra instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

from ..support import (
    CHECKPOINT_COMMIT_SHA,
    CHECKPOINT_REPO_ID,
    CODEC_COMMIT_SHA,
    CODEC_REPO_ID,
    CODEC_WEIGHTS_FILE,
)
from ..weights import CheckpointReader

ROOT = Path(__file__).resolve().parent
FAMILY = "irodori_tts"
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
MANIFEST = next(m for m in MANIFESTS if m["name"] == "irodori-tts-v5-small-fp32")
# Every manifest stages the same pinned checkpoint and codec files, at its own precision.
assert all(m["external_files"] == MANIFEST["external_files"] for m in MANIFESTS)
OWNER = {case["name"]: m for m in MANIFESTS for case in m["testcases"]}
CASES = {case["name"]: case for m in MANIFESTS for case in m["testcases"]}
SAMPLE_RATE = 48000
HOP_LENGTH = 1920
RELATIVE_L2_MAX = 0.02
REFERENCE_MIN_RMS = 0.01


def _values(config, option):
    return {
        item.strip()
        for raw in config.getoption(option) or ()
        for item in raw.split(",")
        if item.strip()
    }


def _selected_cases(config):
    models, cases = _values(config, "--e2e-model"), _values(config, "--e2e-testcase")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(
            line
            for raw in Path(selection_file).read_text(encoding="utf-8").splitlines()
            if (line := raw.strip()) and not line.startswith("#")
        )
    own_model = bool(models & {FAMILY, *(m["name"] for m in MANIFESTS), *CASES})
    selected = [
        case
        for case in CASES
        if (not models or models & {FAMILY, OWNER[case]["name"], case})
        and (not cases or case in cases)
    ]
    if not selected and (own_model or (not models and cases & CASES.keys())):
        raise pytest.UsageError(
            "No Irodori-TTS E2E case matches the combined model and testcase selection"
        )
    if not models and not cases:
        selected = [
            pytest.param(case, marks=pytest.mark.skip(reason="select Irodori-TTS E2E explicitly"))
            for case in selected
        ]
    return selected


def pytest_generate_tests(metafunc):
    if "case_name" in metafunc.fixturenames:
        metafunc.parametrize("case_name", _selected_cases(metafunc.config))


def _expected_external_files() -> dict[str, str]:
    return {
        "model.safetensors": (
            f"https://huggingface.co/{CHECKPOINT_REPO_ID}/resolve/{CHECKPOINT_COMMIT_SHA}/model.safetensors"
        ),
        "architecture.svg": (
            f"https://huggingface.co/{CHECKPOINT_REPO_ID}/resolve/{CHECKPOINT_COMMIT_SHA}/architecture.svg"
        ),
        "tokenizer/tokenizer.json": (
            f"https://huggingface.co/{CHECKPOINT_REPO_ID}/resolve/{CHECKPOINT_COMMIT_SHA}/tokenizer/tokenizer.json"
        ),
        "tokenizer/tokenizer_config.json": (
            f"https://huggingface.co/{CHECKPOINT_REPO_ID}/resolve/{CHECKPOINT_COMMIT_SHA}/tokenizer/tokenizer_config.json"
        ),
        CODEC_WEIGHTS_FILE: (
            f"https://huggingface.co/{CODEC_REPO_ID}/resolve/{CODEC_COMMIT_SHA}/{CODEC_WEIGHTS_FILE}"
        ),
    }


EXPECTED_FILE_BYTES = {
    "model.safetensors": 4747968826,
    "architecture.svg": 11811,
    "tokenizer/tokenizer.json": 6721090,
    "tokenizer/tokenizer_config.json": 928,
    CODEC_WEIGHTS_FILE: 429620065,
}


def _validate_asset_structure(rel: str, path: Path) -> None:
    if rel == "architecture.svg":
        text = path.read_text(encoding="utf-8").strip()
        if not (text.startswith("<svg") or text.startswith("<?xml")) or "</svg>" not in text:
            raise ValueError(f"Irodori-TTS asset {rel!r} at {path} is not a valid SVG document")
        return
    if rel == "tokenizer/tokenizer_config.json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Irodori-TTS asset {rel!r} at {path} must be a JSON object")
        return
    if rel == "tokenizer/tokenizer.json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("version") != "1.0"
            or not isinstance(payload.get("model"), dict)
            or payload["model"].get("type") != "Unigram"
        ):
            raise ValueError(
                f"Irodori-TTS asset {rel!r} at {path} must be a version 1.0 Unigram tokenizer"
            )
        return
    if rel == "model.safetensors":
        with CheckpointReader(path) as reader:
            if not reader._header:
                raise ValueError(
                    f"Irodori-TTS asset {rel!r} at {path} has empty safetensors header"
                )
        return
    if rel == CODEC_WEIGHTS_FILE:
        if not zipfile.is_zipfile(path):
            raise ValueError(f"Irodori-TTS asset {rel!r} at {path} is not a valid PyTorch archive")


def _verify_pinned_assets(model_dir: Path, codec_path: Path) -> dict[str, int]:
    file_map = {
        "model.safetensors": model_dir / "model.safetensors",
        "architecture.svg": model_dir / "architecture.svg",
        "tokenizer/tokenizer.json": model_dir / "tokenizer" / "tokenizer.json",
        "tokenizer/tokenizer_config.json": model_dir / "tokenizer" / "tokenizer_config.json",
        CODEC_WEIGHTS_FILE: codec_path,
    }
    observed_bytes: dict[str, int] = {}
    for rel, path in file_map.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing required Irodori-TTS asset {rel!r} at {path}")
        actual_size = path.stat().st_size
        expected_size = EXPECTED_FILE_BYTES[rel]
        if actual_size != expected_size:
            raise ValueError(
                f"Irodori-TTS asset {rel!r} size mismatch at {path}: "
                f"got {actual_size} bytes, expected {expected_size} bytes"
            )
        _validate_asset_structure(rel, path)
        observed_bytes[rel] = actual_size
    return observed_bytes


def _resolve_model_and_codec() -> tuple[Path, Path, str, dict[str, int]]:
    declared = {entry["path"]: entry["url"] for entry in MANIFEST["external_files"]}
    if declared != _expected_external_files():
        raise ValueError(
            "Irodori-TTS external_files must stage the pinned checkpoint, tokenizer, and DACVAE codec weights"
        )
    # Standard staging env var set by tools/community_gpu_ci.py for manifest external_files.
    assets = os.environ.get("TRTMC_IRODORI_TTS_MODEL_DIR")
    if assets is not None:
        root = Path(assets).resolve()
        if all((root / rel).is_file() for rel in declared):
            codec_path = root / CODEC_WEIGHTS_FILE
            observed_bytes = _verify_pinned_assets(root, codec_path)
            return root, codec_path, "TRTMC_IRODORI_TTS_MODEL_DIR", observed_bytes
    from huggingface_hub import hf_hub_download, snapshot_download

    model_dir = Path(
        snapshot_download(
            CHECKPOINT_REPO_ID,
            revision=CHECKPOINT_COMMIT_SHA,
            local_files_only=True,
            token=False,
        )
    )
    codec_path = model_dir / CODEC_WEIGHTS_FILE
    if not codec_path.is_file():
        codec_path = Path(
            hf_hub_download(
                CODEC_REPO_ID,
                CODEC_WEIGHTS_FILE,
                revision=CODEC_COMMIT_SHA,
                local_files_only=True,
                token=False,
            )
        )
    observed_bytes = _verify_pinned_assets(model_dir, codec_path)
    return model_dir, codec_path, "huggingface_hub_cache", observed_bytes


def _write_wav(path: Path, samples: np.ndarray) -> None:
    clean = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    encoded = np.rint(np.clip(clean, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        handle.writeframes(encoded.tobytes())


def _waveform_stats(samples: np.ndarray) -> tuple[bool, float]:
    valid_shape = (
        samples.ndim == 1
        and samples.size > 0
        and samples.size % HOP_LENGTH == 0
        and bool(np.isfinite(samples).all())
    )
    if not valid_shape:
        return False, 0.0
    rms = float(np.linalg.norm(samples.astype(np.float64)) / np.sqrt(samples.size))
    return True, rms


def _relative_l2(native: np.ndarray, reference: np.ndarray) -> float:
    baseline = reference.astype(np.float64)
    energy = float(np.linalg.norm(baseline))
    if energy <= 0.0:
        return float("inf")
    return float(np.linalg.norm(native.astype(np.float64) - baseline) / energy)


def _log_spectrum_distance(native: np.ndarray, reference: np.ndarray) -> float:
    """Mean absolute difference of log power spectra (2048-sample Hann frames, hop 480)."""

    def spectrum(samples: np.ndarray) -> np.ndarray:
        window = np.hanning(2049)[:-1]
        frames = np.lib.stride_tricks.sliding_window_view(samples.astype(np.float64), 2048)
        power = np.abs(np.fft.rfft(frames[::480] * window, axis=-1)) ** 2
        return np.log(power + 1e-5)

    return float(np.mean(np.abs(spectrum(native) - spectrum(reference))))


def _waveform_metric(case: dict) -> tuple[str, str, object, float]:
    """Name, label, function and bound of the native-vs-reference waveform check."""
    bound = case.get("max_log_spectrum_distance")
    if bound is None:
        return "relative_l2", "relative L2", _relative_l2, RELATIVE_L2_MAX
    return "log_spectrum_distance", "log power spectrum distance", _log_spectrum_distance, bound


def _run_checked(command, *, env=None):
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"{Path(command[0]).name} exited with status {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )


@pytest.fixture(scope="module")
def built_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("irodori-tts")
    model_dir, dacvae_path, asset_source, verified_file_bytes = _resolve_model_and_codec()

    # Stage a symlinked model directory containing the pinned DACVAE weights.
    staged_dir = root / "checkpoint"
    staged_dir.mkdir()
    for entry in model_dir.iterdir():
        (staged_dir / entry.name).symlink_to(entry)
    if not (staged_dir / CODEC_WEIGHTS_FILE).exists():
        (staged_dir / CODEC_WEIGHTS_FILE).symlink_to(dacvae_path)

    bundles: dict[str, Path] = {}

    def bundle_for(manifest: dict) -> Path:
        if manifest["name"] not in bundles:
            bundle = root / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=staged_dir,
                        output_path=bundle,
                        family=FAMILY,
                        task=manifest["task"],
                        precision=manifest["precision"],
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            bundles[manifest["name"]] = bundle
        return bundles[manifest["name"]]

    return model_dir, dacvae_path, bundle_for, asset_source, verified_file_bytes


def _build_checkpoint_evidence(
    asset_source: str, verified_file_bytes: dict[str, int]
) -> dict[str, object]:
    revision_verified = asset_source == "huggingface_hub_cache"
    evidence: dict[str, object] = {
        "hf_id": CHECKPOINT_REPO_ID,
        "external_files": MANIFEST["external_files"],
        "asset_source": asset_source,
        "revision_verified": revision_verified,
        "verified_file_bytes": verified_file_bytes,
    }
    if revision_verified:
        evidence["hf_revision"] = CHECKPOINT_COMMIT_SHA
    else:
        evidence["expected_hf_revision"] = CHECKPOINT_COMMIT_SHA
    return evidence


@covers_variant(precision="fp32")
def test_independent_reference_e2e(case_name, tmp_path, built_bundle):
    model_dir, dacvae_path, bundle_for, asset_source, verified_file_bytes = built_bundle
    manifest = OWNER[case_name]
    metric_name, metric_label, metric, metric_max = _waveform_metric(CASES[case_name])
    bundle = bundle_for(manifest)
    case_inputs = CASES[case_name]["inputs"]
    text = case_inputs["text"]
    voice_caption = case_inputs.get("voice_caption", "")
    style_caption = case_inputs.get("style_caption", "")
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(text, encoding="utf-8")

    record_evidence("checkpoint", _build_checkpoint_evidence(asset_source, verified_file_bytes))
    evidence_inputs = {
        "prompt": text,
        "prompt_file": prompt_file,
        "seed": 42,
        "num_steps": 40,
    }
    if voice_caption:
        evidence_inputs["voice_caption"] = voice_caption
    if style_caption:
        evidence_inputs["style_caption"] = style_caption
    record_evidence("inputs", evidence_inputs)
    record_evidence(
        "thresholds",
        {
            f"max_{metric_name}": metric_max,
            "min_rms": REFERENCE_MIN_RMS,
        },
    )

    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime)).resolve()

    with evidence_stage("reference"):
        reference_file = tmp_path / "reference.npy"
        ref_cmd = [
            sys.executable,
            str(ROOT / "reference.py"),
            str(model_dir),
            str(dacvae_path),
            str(prompt_file),
            str(reference_file),
            "--seed",
            "42",
            "--num-steps",
            "40",
        ]
        if voice_caption:
            ref_cmd.extend(["--voice-caption", voice_caption])
        if style_caption:
            ref_cmd.extend(["--style-caption", style_caption])
        _run_checked(ref_cmd, env={**os.environ, "HF_HUB_OFFLINE": "1"})
        reference = np.load(reference_file, allow_pickle=False)

    with evidence_stage("native"):
        native_file = tmp_path / "native.f32"
        native_cmd = [
            str(native_build / "test_irodori_tts_sdk_cpp"),
            str(bundle),
            str(runtime),
            str(prompt_file),
            str(native_file),
            "40",
            "0.0",
        ]
        if voice_caption or style_caption:
            native_cmd.extend([voice_caption, style_caption])
        _run_checked(native_cmd)
        native = np.fromfile(native_file, dtype="<f4")

        native_wav = tmp_path / "native.wav"
        reference_wav = tmp_path / "reference.wav"
        _write_wav(native_wav, native)
        _write_wav(reference_wav, reference)

        record_evidence(
            "native",
            {
                "text": f"48 kHz mono PCM · {native.size} samples",
                "audio": native_wav,
                "sample_rate": SAMPLE_RATE,
            },
        )
        record_evidence(
            "reference",
            {
                "text": f"48 kHz mono PCM · {reference.size} samples",
                "audio": reference_wav,
                "sample_rate": SAMPLE_RATE,
            },
        )

        native_valid, native_rms = _waveform_stats(native)
        ref_valid, ref_rms = _waveform_stats(reference)
        same_length = native.shape == reference.shape
        distance = (
            metric(native, reference)
            if (native_valid and ref_valid and same_length)
            else float("inf")
        )
        comparison_checks = [
            {
                "name": "native_rms",
                "label": "Native waveform finite/aligned RMS floor",
                "scope": "independent_reference",
                "actual": native_rms,
                "operator": ">=",
                "expected": REFERENCE_MIN_RMS,
                "passed": native_valid and native_rms >= REFERENCE_MIN_RMS,
            },
            {
                "name": "reference_rms",
                "label": "Reference waveform finite/aligned RMS floor",
                "scope": "independent_reference",
                "actual": ref_rms,
                "operator": ">=",
                "expected": REFERENCE_MIN_RMS,
                "passed": ref_valid and ref_rms >= REFERENCE_MIN_RMS,
            },
            {
                "name": "sample_count_equal",
                "label": "Native vs reference sample count",
                "scope": "independent_reference",
                "actual": int(native.size),
                "operator": "==",
                "expected": int(reference.size),
                "passed": same_length,
            },
            {
                "name": metric_name,
                "label": f"Native vs reference waveform {metric_label}",
                "scope": "independent_reference",
                "actual": distance,
                "operator": "<=",
                "expected": metric_max,
                "passed": distance <= metric_max,
            },
        ]
        if voice_caption and style_caption:
            for label, v_cap, s_cap in (
                ("drop_voice", "", style_caption),
                ("drop_style", voice_caption, ""),
            ):
                ablation_ref_file = tmp_path / f"{label}_ref.npy"
                abl_ref_cmd = [
                    sys.executable,
                    str(ROOT / "reference.py"),
                    str(model_dir),
                    str(dacvae_path),
                    str(prompt_file),
                    str(ablation_ref_file),
                    "--seed",
                    "42",
                    "--num-steps",
                    "40",
                ]
                if v_cap:
                    abl_ref_cmd.extend(["--voice-caption", v_cap])
                if s_cap:
                    abl_ref_cmd.extend(["--style-caption", s_cap])
                _run_checked(abl_ref_cmd, env={**os.environ, "HF_HUB_OFFLINE": "1"})
                ablated_ref = np.load(ablation_ref_file, allow_pickle=False)

                ablation_file = tmp_path / f"{label}.f32"
                _run_checked(
                    [
                        str(native_build / "test_irodori_tts_sdk_cpp"),
                        str(bundle),
                        str(runtime),
                        str(prompt_file),
                        str(ablation_file),
                        "40",
                        "0.0",
                        v_cap,
                        s_cap,
                    ]
                )
                ablated = np.fromfile(ablation_file, dtype="<f4")
                abl_valid, abl_rms = _waveform_stats(ablated)
                abl_ref_valid, abl_ref_rms = _waveform_stats(ablated_ref)
                abl_same_len = ablated.shape == ablated_ref.shape
                abl_parity = (
                    metric(ablated, ablated_ref)
                    if (abl_valid and abl_ref_valid and abl_same_len)
                    else float("inf")
                )
                comparison_checks.extend(
                    [
                        {
                            "name": f"{label}_rms",
                            "label": f"Conditioning ablation ({label}) finite/aligned RMS floor",
                            "scope": "independent_reference",
                            "actual": abl_rms,
                            "operator": ">=",
                            "expected": REFERENCE_MIN_RMS,
                            "passed": abl_valid and abl_rms >= REFERENCE_MIN_RMS,
                        },
                        {
                            "name": f"{label}_reference_rms",
                            "label": f"Conditioning ablation ({label}) reference RMS floor",
                            "scope": "independent_reference",
                            "actual": abl_ref_rms,
                            "operator": ">=",
                            "expected": REFERENCE_MIN_RMS,
                            "passed": abl_ref_valid and abl_ref_rms >= REFERENCE_MIN_RMS,
                        },
                        {
                            "name": f"{label}_sample_count_equal",
                            "label": f"Conditioning ablation ({label}) native vs reference sample count",
                            "scope": "independent_reference",
                            "actual": int(ablated.size),
                            "operator": "==",
                            "expected": int(ablated_ref.size),
                            "passed": abl_same_len,
                        },
                        {
                            "name": f"{label}_parity_{metric_name}",
                            "label": f"Conditioning ablation ({label}) native vs reference {metric_label}",
                            "scope": "independent_reference",
                            "actual": abl_parity,
                            "operator": "<=",
                            "expected": metric_max,
                            "passed": abl_parity <= metric_max,
                        },
                    ]
                )
                if ablated.shape != native.shape:
                    delta_samples = abs(int(ablated.size) - int(native.size))
                    comparison_checks.append(
                        {
                            "name": f"{label}_duration_delta_samples",
                            "label": f"Conditioning ablation ({label}) native sample-count shift",
                            "scope": "independent_reference",
                            "actual": delta_samples,
                            "operator": ">",
                            "expected": 0,
                            "passed": abl_valid and native_valid and delta_samples > 0,
                        }
                    )
                else:
                    ablation_distance = (
                        metric(ablated, native) if (abl_valid and native_valid) else 0.0
                    )
                    comparison_checks.append(
                        {
                            "name": f"{label}_{metric_name}",
                            "label": f"Conditioning ablation ({label}) native {metric_label} divergence",
                            "scope": "independent_reference",
                            "actual": ablation_distance,
                            "operator": ">",
                            "expected": metric_max,
                            "passed": abl_valid and native_valid and ablation_distance > metric_max,
                        }
                    )

        record_evidence(
            "reference_comparison",
            {
                "label": "Irodori-TTS v5 Small PCM",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_wav,
                "reference": reference_wav,
                "checks": comparison_checks,
            },
        )
        failed = [c for c in comparison_checks if not c["passed"]]
        assert not failed, f"Reference comparison failed: {failed}"
