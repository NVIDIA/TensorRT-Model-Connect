# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Latte native CLI, SDK and Diffusers video parity."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "latte"
TASKS = frozenset({"text_to_video"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
DEFAULT_FPS = 8.0
SDK_LANGUAGES = {"c": "C", "cpp": "C++"}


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


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            image_height=manifest["image_height"],
            image_width=manifest["image_width"],
            video_num_frames=manifest["video_num_frames"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )


def _native_cli(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
    directory: Path,
) -> tuple[np.ndarray, dict]:
    from PIL import Image

    args = [
        str(binary),
        "generate-video",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        str(case["prompt"]),
        "--output",
        str(directory),
        "--seed",
        str(case["seed"]),
        "--num-steps",
        str(case["num_steps"]),
        "--guidance-scale",
        str(case["guidance_scale"]),
    ]
    if case.get("negative_prompt"):
        args += ["--set", f"negative_prompt={case['negative_prompt']}"]
    if "fps" in case:
        args += ["--set", f"fps={case['fps']}"]
    completed = subprocess.run(
        args,
        check=True,
        capture_output=True,
        text=True,
        env=_environment(runtime_root),
        timeout=3600,
    )
    payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, f"generate-video printed no single result: {completed.stdout[-500:]}"
    payload = json.loads(payloads[0])
    frames = np.stack(
        [np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8) for path in payload["frames"]]
    )
    return frames, payload


def _sdk_frames(
    native_build: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
    tmp_path: Path,
) -> dict[str, np.ndarray]:
    frames = {}
    for language in SDK_LANGUAGES:
        consumer = native_build / f"test_{FAMILY}_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        output = tmp_path / f"sdk-{language}.f32"
        completed = subprocess.run(
            [
                str(consumer),
                str(bundle),
                str(runtime_root),
                str(case["prompt"]),
                str(case.get("negative_prompt", "")),
                str(case["seed"]),
                str(case["num_steps"]),
                str(case["guidance_scale"]),
                str(float(case.get("fps", DEFAULT_FPS))),
                str(output),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=_environment(runtime_root),
            timeout=3600,
        )
        payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, f"the {language} SDK consumer must print one result"
        payload = json.loads(payloads[0])
        assert payload["task"] == "text_to_video"
        values = np.fromfile(output, dtype=np.float32)
        frames[language] = values.reshape(payload["frames"], payload["height"], payload["width"], 3)
    return frames


def _quantize(frames: np.ndarray) -> np.ndarray:
    assert np.isfinite(frames).all(), "frames must be finite before quantization"
    values = np.clip(frames.astype(np.float32), np.float32(0.0), np.float32(1.0))
    return (values * np.float32(255.0) + np.float32(0.5)).astype(np.uint8)


def _psnr(left: np.ndarray, right: np.ndarray) -> float:
    assert left.shape == right.shape, f"frame shapes differ: {left.shape} vs {right.shape}"
    mse = float(np.mean((left.astype(np.float64) - right.astype(np.float64)) ** 2))
    return 99.0 if mse == 0.0 else 10.0 * float(np.log10(255.0**2 / mse))


def _frame_psnrs(native: np.ndarray, reference: np.ndarray) -> list[float]:
    assert native.shape == reference.shape, (
        f"clip shapes differ: {native.shape} vs {reference.shape}"
    )
    return [_psnr(left, right) for left, right in zip(native, reference, strict=True)]


def _check_row(
    name: str, label: str, scope: str, actual: float, operator: str, expected: float
) -> dict:
    actual, expected = float(actual), float(expected)
    if operator == ">=":
        passed = actual >= expected
    elif operator == "<=":
        passed = actual <= expected
    elif operator == "==":
        passed = actual == expected
    else:
        raise ValueError(f"unsupported operator {operator!r}")
    return {
        "name": name,
        "label": label,
        "scope": scope,
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": passed,
    }


def _animation(frames: np.ndarray, fps: float, path: Path) -> Path | None:
    if not evidence_enabled():
        return None
    from PIL import Image

    try:
        first, *rest = (Image.fromarray(frame) for frame in frames)
        first.save(path, save_all=True, append_images=rest, duration=round(1000.0 / fps), loop=0)
    except (OSError, ValueError) as error:
        record_evidence("attachment_error", {"attachment": path.name, "error": str(error)})
        return None
    return path


def _official(model_dir: Path, manifest: dict, case: dict) -> np.ndarray:
    import torch
    from diffusers import LattePipeline

    matmul = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        pipeline = LattePipeline.from_pretrained(
            str(model_dir),
            torch_dtype=torch.float32,
            local_files_only=True,
        ).to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        latents = torch.randn(
            (1, 4, manifest["video_num_frames"], 64, 64),
            generator=torch.Generator("cpu").manual_seed(case["seed"]),
            dtype=torch.float32,
        )
        # Use ATen convolutions for the stock reference. The cuDNN decoder
        # chooses a high-workspace FP32 convolution on the 512-pixel profile.
        with torch.inference_mode(), torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
            frames = pipeline(
                prompt=case["prompt"],
                negative_prompt=case.get("negative_prompt", ""),
                video_length=manifest["video_num_frames"],
                height=manifest["image_height"],
                width=manifest["image_width"],
                num_inference_steps=case["num_steps"],
                guidance_scale=case["guidance_scale"],
                clean_caption=False,
                decode_chunk_size=1,
                latents=latents,
                output_type="np",
            ).frames[0]
        return _quantize(frames)
    finally:
        torch.set_float32_matmul_precision(matmul)


@pytest.mark.gpu
def test_e2e(case_name: str, tmp_path: Path, request) -> None:
    if case_name == UNMATCHED_TESTCASES:
        _require_collected_testcases(request.config, request.session.items)
    _, manifest, case = CASES[case_name]
    assert manifest["trust_remote_code"] is False
    thresholds = _thresholds(case_name)
    binary, runtime_root, native_build = _runtime()
    model_dir = _model_dir(manifest)
    bundle = tmp_path / manifest["bundle"]
    shape = (manifest["video_num_frames"], manifest["image_height"], manifest["image_width"], 3)
    fps = float(case.get("fps", DEFAULT_FPS))
    record_evidence(
        "inputs", {**case, "height": shape[1], "width": shape[2], "num_frames": shape[0]}
    )

    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        native, payload = _native_cli(binary, runtime_root, bundle, case, tmp_path / "native")
    assert native.shape == shape
    assert payload["conditioned_prefix_frames"] == 0
    assert payload["timestamps_seconds"] == pytest.approx([i / fps for i in range(shape[0])])
    for language, frames in _sdk_frames(native_build, runtime_root, bundle, case, tmp_path).items():
        assert np.array_equal(_quantize(frames), native), f"{language} SDK differs from CLI"

    with evidence_stage("reference"):
        reference = _official(model_dir, manifest, case)
    assert reference.shape == shape
    assert np.std(reference.astype(np.float32)) > 5.0, "reference video has insufficient variation"

    # Calibration: one 16-frame sample on a GB300 with TensorRT 11.5 and
    # Diffusers 0.39.0 gave 77.24 dB mean and 76.61 dB worst-frame PSNR.
    # With the same seed, disabling CFG and replacing the caption gave
    # mean/worst scores of 9.72/9.13 and 6.75/6.38 dB against the healthy
    # native clip, respectively (16 frames per negative control).
    psnr = _frame_psnrs(native, reference)
    checks = [
        _check_row(
            "mean_psnr",
            "Mean frame PSNR (dB)",
            "independent_reference",
            np.mean(psnr),
            ">=",
            thresholds["mean_psnr_min"],
        ),
        _check_row(
            "min_psnr",
            "Minimum frame PSNR (dB)",
            "independent_reference",
            np.min(psnr),
            ">=",
            thresholds["min_psnr_min"],
        ),
    ]
    native_video = _animation(native, fps, tmp_path / "native.gif")
    reference_video = _animation(reference, fps, tmp_path / "reference.gif")
    if evidence_enabled():
        assert native_video and reference_video, "both videos must be retained"
    record_evidence("native", {"video": native_video, "shape": list(shape)})
    record_evidence(
        "reference", {"video": reference_video, "source": "Diffusers LattePipeline (FP32)"}
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Latte native video vs Diffusers LattePipeline",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_video,
            "reference": reference_video,
            "checks": checks,
        },
    )
    for check in checks:
        assert check["passed"], (
            f"{check['name']}: {check['actual']:.3f} dB < {check['expected']:.3f} dB"
        )
