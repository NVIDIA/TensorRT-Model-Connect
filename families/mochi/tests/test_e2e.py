# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mochi text-to-video qualification at a pinned checkpoint."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from families.mochi.checkpoint import Profile
from families.mochi.tests.diffusers_oracle import generate
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "mochi"
TASKS = frozenset({"text_to_video"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()
OWN_NAMES = frozenset({FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())})
UNMATCHED_TESTCASES = "unmatched-testcase-selection"


def _filters(config) -> tuple[set[str], set[str]]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def _collected_cases(items) -> set[str]:
    cases = set()
    for item in items:
        if not re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or ""):
            continue
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
        elif isinstance(parameters.get("case"), dict) and "name" in parameters["case"]:
            cases.add(str(parameters["case"]["name"]))
    cases.discard(UNMATCHED_TESTCASES)
    return cases


def _require_collected_testcases(config, items) -> None:
    _, testcase_filters = _filters(config)
    if not testcase_filters & _collected_cases(items):
        pytest.fail(
            f"--e2e-testcase {', '.join(sorted(testcase_filters))} matches no E2E case "
            f"collected in this session; {FAMILY}'s testcases are {', '.join(sorted(CASES))}"
        )
    pytest.skip(f"no {FAMILY} testcase is selected")


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    if not selected and model_filters & OWN_NAMES:
        raise pytest.UsageError(
            f"no {FAMILY} testcase matches the explicit selection (--e2e-testcase "
            f"{', '.join(sorted(testcase_filters))}); its testcases are {', '.join(sorted(CASES))}"
        )
    if not selected and not model_filters:
        return [UNMATCHED_TESTCASES], True
    return sorted(selected), True


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build = _required_path(
        os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR"
    )
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root, native_build


def _thresholds(case_name: str) -> dict:
    path = TEST_ROOT / "thresholds" / f"{case_name}.json"
    assert path.is_file(), f"selected {FAMILY} E2E requires exact thresholds: {path}"
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _environment(runtime_root: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    return env


def _one_payload(args: list[str], runtime_root: Path) -> dict:
    completed = subprocess.run(
        args,
        capture_output=True,
        text=True,
        env=_environment(runtime_root),
        timeout=3600,
    )
    assert completed.returncode == 0, (
        f"{args[0]} exited with {completed.returncode}\n{completed.stderr}"
    )
    payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, completed.stdout
    return json.loads(payloads[0])


def _native_and_sdk(
    binary: Path,
    runtime: Path,
    native: Path,
    bundle: Path,
    case: dict,
    latent_file: Path,
    tmp_path: Path,
) -> np.ndarray:
    from PIL import Image

    result = _one_payload(
        [
            str(binary),
            "generate-video",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompt"],
            "--output",
            str(tmp_path / "frames"),
            "--initial-latents-raw",
            str(latent_file),
            "--num-steps",
            str(case["num_steps"]),
            "--guidance-scale",
            str(case["guidance_scale"]),
            "--set",
            f"fps={case['fps']}",
            "--set",
            f"negative_prompt={case['negative_prompt']}",
        ],
        runtime,
    )
    frames = []
    for path in result["frames"]:
        with Image.open(path) as image:
            frames.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    native_frames = np.stack(frames)
    sdk_frames = {}
    for language in ("c", "cpp"):
        output = tmp_path / f"sdk_{language}.f32"
        args = [
            str(native / f"test_mochi_sdk_{language}"),
            str(bundle),
            str(runtime),
            case["prompt"],
            case["negative_prompt"],
            str(case["seed"]),
            str(case["num_steps"]),
            str(case["guidance_scale"]),
            str(case["fps"]),
            str(output),
            str(latent_file),
        ]
        sdk = _one_payload(args, runtime)
        assert sdk["task"] == "text_to_video"
        assert (sdk["frames"], sdk["height"], sdk["width"], 3) == native_frames.shape
        sdk_frames[language] = np.fromfile(output, np.float32).reshape(native_frames.shape)
        pixels = np.rint(sdk_frames[language] * 255).astype(np.int16)
        assert np.max(np.abs(pixels - native_frames.astype(np.int16))) <= 1
    np.testing.assert_array_equal(sdk_frames["c"], sdk_frames["cpp"])
    return native_frames


def _psnr(expected: np.ndarray, actual: np.ndarray) -> np.ndarray:
    mse = np.mean(np.square(expected.astype(np.float64) - actual), axis=(1, 2, 3))
    # The 8-bit video metric is capped well above the thresholds even for an exact match.
    return 10 * np.log10(255**2 / np.maximum(mse, 1e-9))


def _video_preview(frames: np.ndarray, path: Path, fps: int) -> Path:
    from PIL import Image

    video = [Image.fromarray(frame, mode="RGB") for frame in frames]
    video[0].save(
        path,
        save_all=True,
        append_images=video[1:],
        duration=round(1000 / fps),
        loop=0,
        lossless=True,
    )
    return path


def _check(name: str, label: str, value: float, minimum: float) -> dict:
    return {
        "name": name,
        "label": label,
        "scope": "independent_reference",
        "actual": value,
        "operator": ">=",
        "expected": minimum,
        "passed": value >= minimum,
    }


def test_e2e(case_name: str, tmp_path: Path, request) -> None:
    if case_name == UNMATCHED_TESTCASES:
        _require_collected_testcases(request.config, request.session.items)
    import torch

    _, manifest, case = CASES[case_name]
    binary, runtime, native = _runtime()
    checkpoint = _model_dir(manifest)
    profile = Profile(
        manifest["image_height"], manifest["image_width"], manifest["video_num_frames"]
    )
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            image_height=profile.height,
            image_width=profile.width,
            video_num_frames=profile.frames,
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )

    # Use the same initial noise bytes for the CLI, both SDKs and the independent oracle.
    generator = torch.Generator(device="cpu").manual_seed(case["seed"])
    latent_file = tmp_path / "initial_latents.f32"
    torch.randn(profile.latent_shape, generator=generator).numpy().astype("<f4").tofile(latent_file)
    latents = np.fromfile(latent_file, dtype="<f4").reshape(profile.latent_shape)
    native_frames = _native_and_sdk(binary, runtime, native, bundle, case, latent_file, tmp_path)
    reference = generate(
        checkpoint,
        prompt=case["prompt"],
        negative_prompt=case["negative_prompt"],
        height=profile.height,
        width=profile.width,
        num_frames=profile.frames,
        steps=case["num_steps"],
        guidance=case["guidance_scale"],
        latents=latents,
    )
    assert (
        reference.shape == native_frames.shape == (profile.frames, profile.height, profile.width, 3)
    )
    assert np.isfinite(reference).all() and 0 <= reference.min() <= reference.max() <= 1
    ref_frames = np.rint(reference * 255).astype(np.uint8)
    assert float(np.std(ref_frames)) > 8.0 and float(np.std(native_frames)) > 8.0
    per_frame = _psnr(ref_frames, native_frames)
    thresholds = _thresholds(case_name)
    average_psnr = float(np.mean(per_frame))
    minimum_psnr = float(np.min(per_frame))
    checks = [
        _check("mean_psnr", "Mean frame PSNR (dB)", average_psnr, thresholds["min_clip_psnr"]),
        _check("worst_psnr", "Worst frame PSNR (dB)", minimum_psnr, thresholds["min_frame_psnr"]),
    ]
    native_path = _video_preview(native_frames, tmp_path / "native.webp", case["fps"])
    reference_path = _video_preview(ref_frames, tmp_path / "diffusers.webp", case["fps"])
    record_evidence(
        "inputs",
        {
            "prompt": case["prompt"],
            "negative_prompt": case["negative_prompt"],
            "steps": case["num_steps"],
            "seed": case["seed"],
            "guidance_scale": case["guidance_scale"],
            "initial_latents": latents,
            "initial_latents_file": latent_file.name,
        },
    )
    record_evidence(
        "native",
        {
            "video": native_path,
            "text": "TensorRT video from the recorded prompt.",
            "C_and_CXX_SDK_equal": True,
        },
    )
    record_evidence(
        "reference",
        {
            "video": reference_path,
            "text": "Diffusers video from the same prompt and initial latents.",
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Matched prompt and initial latents",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert all(check["passed"] for check in checks), checks
