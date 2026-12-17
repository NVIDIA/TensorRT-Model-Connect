# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full merged checkpoint -> native audio-video Task -> original source pipeline."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/joy-echo15-dmd-fp32.json").read_text())
REFERENCE = json.loads((ROOT / "reference-source.json").read_text())


def selected(config, case):
    names = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option) or []:
            names.update(x.strip() for x in raw.split(",") if x.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        names.update(
            x.strip()
            for x in Path(models_file).read_text().splitlines()
            if x.strip() and not x.lstrip().startswith("#")
        )
    return (not names and os.environ.get("TRTMC_E2E") == "1") or bool(
        names & {MANIFEST["family"], MANIFEST["name"], case["name"]}
    )


def checkpoint_directory(staging):
    explicit = os.environ.get("TRTMC_JOY_ECHO_MODEL_DIR")
    if explicit:
        directory = Path(explicit).resolve()
        if (
            not (directory / "modular_model_index.json").is_file()
            or not (directory / "gemma" / "config.json").is_file()
        ):
            raise ValueError(
                "TRTMC_JOY_ECHO_MODEL_DIR requires the Echo release and its gemma companion"
            )
        return directory

    from huggingface_hub import snapshot_download

    base = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    (gemma_dependency,) = MANIFEST["hf_dependencies"]
    if gemma_dependency != {
        "repo_id": MANIFEST["companion_hf_id"],
        "revision": MANIFEST["companion_hf_revision"],
    }:
        raise ValueError("Joy Echo CI must stage the same pinned Gemma companion")
    gemma = Path(snapshot_download(**gemma_dependency, local_files_only=True))
    for entry in base.iterdir():
        if entry.name != "gemma":
            (staging / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    (staging / "gemma").symlink_to(gemma, target_is_directory=True)
    return staging


def reference_directory():
    value = os.environ.get("TRTMC_REFERENCE_SOURCE_DIR")
    if not value:
        raise ValueError("set TRTMC_REFERENCE_SOURCE_DIR to the pinned Joy Echo checkout")
    source = Path(value).resolve()
    git = ["git", "-c", "safe.directory=" + str(source), "-C", str(source)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    modifications = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if revision != REFERENCE["revision"] or modifications:
        raise ValueError("Joy Echo requires the unmodified publisher reference revision")
    return source


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    return checkpoint_directory(tmp_path_factory.mktemp("joy_echo_checkpoint"))


@pytest.fixture(scope="module")
def reference_source():
    return reference_directory()


@pytest.fixture(scope="module")
def reference_python():
    explicit = os.environ.get("TRTMC_JOY_ECHO_REFERENCE_PYTHON")
    if explicit:
        interpreter = shutil.which(explicit)
        if interpreter is None:
            raise ValueError("TRTMC_JOY_ECHO_REFERENCE_PYTHON must name a Python executable")
        return interpreter
    if MANIFEST["reference_environment"] != "isolated":
        raise ValueError("Joy Echo requires an isolated publisher reference environment")
    return str(prepared_python(ROOT.parents[2], MANIFEST["family"], dict(os.environ)))


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    target = tmp_path_factory.mktemp("joy_echo") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=target,
                family="joy_echo",
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return target


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    if not selected(request.config, case):
        pytest.skip("real E2E requires explicit selection")
    directory = request.getfixturevalue("checkpoint")
    source = request.getfixturevalue("reference_source")
    interpreter = request.getfixturevalue("reference_python")
    target = request.getfixturevalue("bundle")
    inputs = tmp_path / "input.json"
    inputs.write_text(json.dumps({key: case[key] for key in ("prompt", "seed")}))
    native, reference = tmp_path / "native.json", tmp_path / "reference.npz"
    native_video = native.with_name(f"{native.name}.video.f32")
    native_audio = native.with_name(f"{native.name}.audio.f32")
    native_trace = tmp_path / "native.stages.raw"
    reference_trace = reference.with_suffix(".stages.npz")
    trace_env = {"TRTMC_JOY_ECHO_TEST_TRACE": str(native_trace)} if evidence_enabled() else {}
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(directory),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
            "companion_hf_id": MANIFEST["companion_hf_id"],
            "companion_hf_revision": MANIFEST["companion_hf_revision"],
            "reference_revision": REFERENCE["revision"],
        },
    )
    with evidence_stage("native"):
        subprocess.run(
            [
                str(
                    Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime)
                    / "test_joy_echo_sdk_cpp"
                ),
                str(target),
                str(runtime),
                str(inputs),
                str(native),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=3600,
            env={**os.environ, **trace_env},
        )
        record_evidence("native", {"output": native, "video": native_video, "audio": native_audio})
        if native_trace.is_file():
            record_evidence("native_stages", native_trace)
    with evidence_stage("reference"):
        subprocess.run(
            [
                interpreter,
                str(ROOT / "reference.py"),
                "--checkpoint",
                str(directory),
                "--source",
                str(source),
                "--input",
                str(inputs),
                "--output",
                str(reference),
                *(["--native-trace", str(native_trace)] if native_trace.is_file() else []),
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=1800,
        )
        record_evidence(
            "reference", {"output": reference, "source_revision": REFERENCE["revision"]}
        )
        if reference_trace.is_file():
            record_evidence("reference_stages", reference_trace)
    info = json.loads(native.read_text())
    assert info == {
        "height": 256,
        "width": 256,
        "channels": 3,
        "frames": 9,
        "timestamps": [i / 25 for i in range(9)],
        "sample_rate": 48000,
        "audio_channels": 2,
        "audio_values": 34560,
        "audio_start_seconds": 0.0,
    }
    actual_video = np.fromfile(native_video, dtype=np.float32).reshape(9, 256, 256, 3)
    actual_audio = np.fromfile(native_audio, dtype=np.float32).reshape(17280, 2)
    with np.load(reference) as arrays:
        expected_video, expected_audio = arrays["video"], arrays["audio"]
    assert expected_video.shape == actual_video.shape and expected_audio.shape == actual_audio.shape
    assert np.isfinite(actual_video).all() and np.isfinite(actual_audio).all()
    assert np.isfinite(expected_video).all() and np.isfinite(expected_audio).all()
    assert actual_video.min() >= 0 and actual_video.max() <= 1
    video_delta = actual_video.astype(np.float64) - expected_video.astype(np.float64)
    audio_delta = actual_audio.astype(np.float64) - expected_audio.astype(np.float64)
    psnr = -10 * np.log10(max(float(np.mean(video_delta**2)), 1e-30))
    snr = 10 * np.log10(
        max(float(np.mean(expected_audio.astype(np.float64) ** 2)), 1e-30)
        / max(float(np.mean(audio_delta**2)), 1e-30)
    )
    metrics = {
        "video_max_absolute_error": float(np.abs(video_delta).max()),
        "video_mean_absolute_error": float(np.abs(video_delta).mean()),
        "video_psnr_db": float(psnr),
        "audio_max_absolute_error": float(np.abs(audio_delta).max()),
        "audio_snr_db": float(snr),
    }
    if reference_trace.is_file():
        with np.load(reference_trace) as stages:
            same_latent_frames = stages["video_from_native_latent"]
        record_evidence(
            "video_decoder_same_latent",
            {
                "max_absolute_error": float(np.abs(actual_video - same_latent_frames).max()),
                "upstream_max_absolute_error": float(
                    np.abs(expected_video - same_latent_frames).max()
                ),
            },
        )
    record_evidence("metrics", metrics)
    record_evidence(
        "thresholds", {"video": MANIFEST["video_thresholds"], "audio": MANIFEST["audio_thresholds"]}
    )
    with evidence_stage("compare"):
        assert (
            metrics["video_max_absolute_error"]
            <= MANIFEST["video_thresholds"]["max_absolute_error"]
        )
        assert (
            metrics["video_mean_absolute_error"]
            <= MANIFEST["video_thresholds"]["mean_absolute_error"]
        )
        assert psnr >= MANIFEST["video_thresholds"]["minimum_psnr_db"]
        assert (
            metrics["audio_max_absolute_error"]
            <= MANIFEST["audio_thresholds"]["max_absolute_error"]
        )
        assert snr >= MANIFEST["audio_thresholds"]["minimum_snr_db"]
