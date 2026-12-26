# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One complete checkpoint-to-native-synchronized-AV path and official oracle."""

import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence


FAMILY = "ltx2"
ROOT = Path(__file__).resolve().parent
CASES = {}
for manifest_path in sorted((ROOT / "manifests").glob("*.json")):
    manifest = json.loads(manifest_path.read_text())
    assert manifest["family"] == FAMILY
    assert manifest["task"] == "text_to_audio_video"
    for case in manifest["testcases"]:
        assert case["name"] not in CASES
        CASES[case["name"]] = (manifest, case)


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for option, target in (("--e2e-model", models), ("--e2e-testcase", cases)):
        for raw in metafunc.config.getoption(option) or []:
            target.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    parameters = []
    for name, (manifest, _) in CASES.items():
        if models and not ({FAMILY, manifest["name"], name} & models):
            continue
        if cases and name not in cases:
            continue
        parameters.append(
            name
            if models or cases
            else pytest.param(name, marks=pytest.mark.skip(reason="select this GPU E2E explicitly"))
        )
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    explicit = os.environ.get("TRTMC_LTX2_MODEL_DIR")
    if explicit:
        directory = Path(explicit)
    else:
        from huggingface_hub import snapshot_download

        directory = Path(
            snapshot_download(
                repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
            )
        )
    assert (directory / "model_index.json").is_file()
    assert (directory / "transformer" / "diffusion_pytorch_model.safetensors.index.json").is_file()
    return directory.resolve()


def _section(bundle, name):
    with bundle.open("rb") as stream:
        assert stream.read(8) == b"BUNDLE\x01\x00"
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        entry = header["sections"][name]
        stream.seek(16 + size + entry["offset"])
        return stream.read(entry["length"])


def _cosine(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1), np.asarray(b, np.float64).reshape(-1)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    assert denominator > 0, "zero-valued output cannot establish model parity"
    return float(np.dot(a, b) / denominator)


def _reference(model_dir, manifest, case, output, trace_dir):
    interpreter = os.environ.get("TRTMC_LTX2_REFERENCE_PYTHON", sys.executable)
    command = [
        interpreter,
        str(ROOT / "reference.py"),
        "--model-dir",
        str(model_dir),
        "--output",
        str(output),
        "--prompt",
        case["prompt"],
        "--negative-prompt",
        case["negative_prompt"],
        "--seed",
        str(case["seed"]),
        "--height",
        str(manifest["image_height"]),
        "--width",
        str(manifest["image_width"]),
        "--num-frames",
        str(manifest["video_num_frames"]),
        "--frame-rate",
        str(case["frame_rate"]),
        "--text-length",
        str(manifest["max_sequence_length"]),
        "--steps",
        str(case["num_inference_steps"]),
        "--guidance-scale",
        str(case["guidance_scale"]),
    ]
    if trace_dir is not None:
        command.extend(["--trace-dir", str(trace_dir)])
    record_evidence("reference_command", command)
    subprocess.run(command, check=True)


def _record_audio_trace(role, trace_dir, suffix, staged_dir=None):
    names = (
        "negative_audio_context",
        "positive_audio_context",
        "first_negative_audio_velocity",
        "first_positive_audio_velocity",
        "first_guided_audio_velocity",
        "first_audio_latents",
        "final_audio_latents",
    )
    paths = {name: trace_dir / f"{name}{suffix}" for name in names}
    if staged_dir is not None:
        staged_dir.mkdir(exist_ok=True)
        paths = {
            name: Path(shutil.copyfile(path, staged_dir / path.name))
            for name, path in paths.items()
            if path.is_file() and not path.is_symlink()
        }
    record_evidence(role, paths)


def _run_native_sdk(command, tmp_path, collect_trace):
    env = os.environ.copy() if collect_trace else None
    trace_root = (
        env.setdefault("TRTMC_LTX2_TRACE_DIR", str(tmp_path / "native-trace"))
        if env is not None
        else ""
    )
    if not trace_root:
        subprocess.run(command, env=env, check=True)
        return

    trace_root = Path(trace_root)
    existing = set(trace_root.glob("run-*"))
    with subprocess.Popen(command, env=env) as process:
        subprocess.CompletedProcess(command, process.wait()).check_returncode()
        pid = process.pid

    for run_dir in sorted(set(trace_root.glob("run-*")) - existing):
        if run_dir.is_symlink():
            continue
        try:
            trace = json.loads((run_dir / "trace.json").read_text())
        except (OSError, ValueError):
            continue
        if (
            isinstance(trace, dict)
            and trace.get("process_id") == pid
            and trace.get("status") == "complete"
        ):
            _record_audio_trace(
                "native_audio_trace", run_dir, ".f32", tmp_path / "native-audio-evidence"
            )
            return


def test_direct_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    assert case["negative_prompt"] == "", "LTX-2 native profile requires an empty negative prompt"
    record_evidence("inputs", {"manifest": manifest, "case": case})
    model_dir = _checkpoint(manifest)
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve()
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / "libtrtmc_model_ltx2.so").is_file()
    for executable in ("test_ltx2_sdk_c", "test_ltx2_sdk_cpp", "test_ltx2_tokenizer"):
        assert (native_build / executable).is_file(), f"selected E2E requires {executable}"
    # These initial-case gates are fixed before the full-model comparison.
    limits = {
        "video_rmse": 0.03,
        "video_centered_cosine": 0.99,
        "audio_relative_l2": 0.1,
        "audio_cosine": 0.995,
    }
    override = ROOT / "thresholds" / (case_name + ".json")
    if override.is_file():
        limits.update(json.loads(override.read_text())["threshold_overrides"])
    record_evidence("thresholds", limits)
    collect_trace = evidence_enabled()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
                video_num_frames=manifest["video_num_frames"],
            )
        )
    with evidence_stage("reference"):
        reference_path = tmp_path / "reference.npz"
        reference_trace = tmp_path / "reference-trace" if collect_trace else None
        _reference(model_dir, manifest, case, reference_path, reference_trace)
        reference = np.load(reference_path)
        record_evidence("reference", reference_path)
        if reference_trace is not None:
            _record_audio_trace("reference_audio_trace", reference_trace, ".npy")
        # The supplied upstream operands must reconstruct exactly the normalized
        # RandomState noise generated by the native family sampler.
        assert float(reference["video_preparation_max_error"]) == 0.0
        assert float(reference["audio_preparation_max_error"]) == 0.0
        initial_video = (
            reference["initial_video_latents"].transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)
        )
        initial_audio = reference["initial_audio_latents"].transpose(0, 2, 1, 3).reshape(1, -1, 128)
        np.testing.assert_array_equal(reference["prepared_video_latents"], initial_video)
        np.testing.assert_array_equal(reference["prepared_audio_latents"], initial_audio)
    with evidence_stage("runtime_contract"):
        runtime = json.loads(_section(bundle, "runtime.json"))
        # A different Euler schedule is a different workload even if a short
        # decoded clip happens to resemble the selected reference.
        np.testing.assert_array_equal(
            np.asarray(runtime["sigmas"], np.float32), reference["sigmas"]
        )
        np.testing.assert_array_equal(
            np.asarray(runtime["timesteps"], np.float32), reference["timesteps"]
        )
        assert runtime["guidance_scale"] == case["guidance_scale"]
        for prefix, text in (("positive", case["prompt"]), ("negative", case["negative_prompt"])):
            result = subprocess.run(
                [
                    str(native_build / "test_ltx2_tokenizer"),
                    str(model_dir / "tokenizer" / "tokenizer.json"),
                    text,
                    str(manifest["max_sequence_length"]),
                ],
                check=True,
                text=True,
                capture_output=True,
            )
            actual = json.loads(result.stdout)
            np.testing.assert_array_equal(
                np.asarray(actual["input_ids"], np.int32).reshape(1, -1),
                reference[prefix + "_input_ids"],
            )
            np.testing.assert_array_equal(
                np.asarray(actual["attention_mask"], np.int32).reshape(1, -1),
                reference[prefix + "_attention_mask"],
            )
    with evidence_stage("native_sdk"):
        stem = tmp_path / "native"
        command = [
            str(native_build / "test_ltx2_sdk_cpp"),
            str(bundle),
            str(runtime_root),
            str(stem),
            case["prompt"],
            str(case["seed"]),
        ]
        record_evidence("native_command", command)
        _run_native_sdk(command, tmp_path, collect_trace)
        # C and C++ exercise the same public Task from independently compiled consumers.
        subprocess.run(
            [
                str(native_build / "test_ltx2_sdk_c"),
                str(bundle),
                str(runtime_root),
                case["prompt"],
                str(case["seed"]),
            ],
            check=True,
        )

        metadata = json.loads(stem.with_suffix(".json").read_text())
        native_video = stem.with_suffix(".video.f32")
        native_audio = stem.with_suffix(".audio.f32")
        record_evidence(
            "native", {"metadata": metadata, "video": native_video, "audio": native_audio}
        )
        actual_video = np.fromfile(native_video, dtype="<f4")
        video_shape = (
            manifest["video_num_frames"],
            manifest["image_height"],
            manifest["image_width"],
            3,
        )
        assert actual_video.size == int(np.prod(video_shape))
        actual_video = actual_video.reshape(video_shape)
        actual_audio = np.fromfile(native_audio, dtype="<f4")
        assert actual_audio.size % 2 == 0 and actual_audio.size > 0
        actual_audio = actual_audio.reshape(-1, 2)
        expected_video, expected_audio = reference["frames"], reference["audio"]
        assert actual_video.shape == expected_video.shape
        assert actual_audio.shape == expected_audio.shape
        assert np.isfinite(actual_video).all() and np.isfinite(actual_audio).all()
        assert np.isfinite(expected_video).all() and np.isfinite(expected_audio).all()
        assert 0.0 <= actual_video.min() <= actual_video.max() <= 1.0
        assert metadata["width"] == manifest["image_width"]
        assert metadata["height"] == manifest["image_height"]
        assert metadata["num_frames"] == manifest["video_num_frames"]
        assert metadata["channels"] == 3
        assert metadata["fps"] == case["frame_rate"]
        assert metadata["sample_rate"] == int(reference["sample_rate"]) == 24000
        assert metadata["audio_channels"] == 2
        assert metadata["audio_samples"] == actual_audio.size
        assert metadata["audio_frames"] == actual_audio.shape[0]
        assert metadata["audio_start_seconds"] == float(reference["audio_start_seconds"]) == 0.0
        np.testing.assert_allclose(
            metadata["timestamps_seconds"], reference["timestamps_seconds"], rtol=0, atol=1e-12
        )
        video_rmse = float(np.sqrt(np.mean((actual_video - expected_video) ** 2)))
        video_cosine = _cosine(
            actual_video - actual_video.mean(), expected_video - expected_video.mean()
        )
        audio_relative = float(
            np.linalg.norm(actual_audio.astype(np.float64) - expected_audio)
            / np.linalg.norm(expected_audio.astype(np.float64))
        )
        audio_cosine = _cosine(actual_audio, expected_audio)
        record_evidence("video_rmse", video_rmse)
        record_evidence("video_centered_cosine", video_cosine)
        record_evidence("audio_relative_l2", audio_relative)
        record_evidence("audio_cosine", audio_cosine)
        assert video_rmse <= limits["video_rmse"]
        assert video_cosine >= limits["video_centered_cosine"]
        assert audio_relative <= limits["audio_relative_l2"]
        assert audio_cosine >= limits["audio_cosine"]
