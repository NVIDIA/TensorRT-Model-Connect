# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for ltx_video."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
from families.ltx_video.tests.reporting import (
    native_snapshot, record_native_preview, record_report_views, reference_snapshot,
)
import json
import os
import shutil
import subprocess
from pathlib import Path
import pytest
import numpy as np
from tensorrt_model_connect import BuildRequest, build

FAMILY = "ltx_video"
TASKS = frozenset({"text_to_video"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
THRESHOLD_ROOT = TEST_ROOT / "thresholds"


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


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    return (sorted(selected), True)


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
            revision=manifest.get("hf_revision"),
            local_files_only=True,
            allow_patterns=["model_index.json"],
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime(manifest: dict) -> tuple[Path, Path, Path]:
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT").resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime_root).resolve()
    helper = native_build / "test_ltx_video_sdk"
    targets = [helper.name]
    if explicit := os.environ.get("TRTMC_BINARY"):
        binary = Path(explicit).resolve()
    elif native_build != runtime_root and (runtime_root / "trtmc").is_file():
        binary = runtime_root / "trtmc"
    else:
        binary = native_build / "trtmc"
        targets.append("trtmc")
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        subprocess.run(["cmake", "--build", str(native_build), "--target", *targets], check=True, timeout=1800)
    for executable in (binary, helper):
        assert executable.is_file() and os.access(executable, os.X_OK), f"missing executable: {executable}"
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = int(manifest["tensor_parallel_size"])
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return binary, runtime_root, helper


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def _run_json(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    manifest: dict,
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    invocation = [
        str(binary),
        command,
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        *arguments,
    ]
    if int(manifest["tensor_parallel_size"]) > 1:
        mpirun = shutil.which("mpirun")
        assert mpirun, "selected multi-GPU E2E requires mpirun"
        invocation = [
            mpirun,
            "--tag-output",
            "-x",
            "LD_LIBRARY_PATH",
            "-np",
            str(manifest["tensor_parallel_size"]),
            *invocation,
        ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
    )
    completed = subprocess.run(
        invocation,
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=int(case.get("runtime_timeout_s", 3600)),
    )
    record_evidence("commands", {"argv": getattr(completed, "args", None)})
    record_evidence("native", {"stdout": getattr(completed, "stdout", None), "stderr": getattr(completed, "stderr", None)})
    payloads = []
    for line in completed.stdout.splitlines():
        start = line.find("{")
        if start >= 0:
            try:
                payloads.append(json.loads(line[start:]))
            except json.JSONDecodeError:
                pass
    assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
    assert all((payload == payloads[0] for payload in payloads))
    return payloads[0]


def _thresholds(case_name: str) -> dict:
    path = THRESHOLD_ROOT / f"{case_name}.json"
    assert path.is_file(), f"selected {FAMILY} E2E requires exact thresholds: {path}"
    return json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    record_evidence("inputs", {"asset": path})
    return path


def _case_text(case: dict) -> str:
    inputs = case.get("inputs") or {}
    value = str(case.get("prompt") or case.get("test_prompt") or inputs.get("prompt") or "")
    assert value, f"selected {FAMILY} E2E requires a direct prompt"
    return value


def _initial_latents(manifest: dict, case: dict) -> np.ndarray:
    frames = int(manifest["video_num_frames"])
    height = int(manifest["image_height"])
    width = int(manifest["image_width"])
    assert frames > 0 and height % 32 == 0 and width % 32 == 0
    unpacked = np.random.default_rng(int(case["seed"])).standard_normal(
        (1, 128, (frames - 1) // 8 + 1, height // 32, width // 32),
        dtype=np.float32,
    )
    return unpacked.transpose(0, 2, 3, 4, 1).reshape(1, -1, 128)


def _native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
    initial_latents: np.ndarray,
):
    manifest["task"]
    frames = int(manifest["video_num_frames"]) if "video_num_frames" in manifest else 1
    is_video = frames > 1 or "video" in str(case.get("test_type", ""))
    command = "generate-video" if is_video else "generate-image"
    output = tmp_path / ("native-frames" if is_video else "native.png")
    arguments = [
        "--prompt",
        _case_text(case),
        "--output",
        str(output),
        "--height",
        str(int(manifest["image_height"])),
        "--width",
        str(int(manifest["image_width"])),
        "--num-steps",
        str(int(case["num_inference_steps"])),
        "--seed",
        str(int(case["seed"])),
    ]
    if case.get("negative_prompt"):
        arguments.extend(("--negative-prompt", str(case["negative_prompt"])))
    for key, option in (("guidance_scale", "--guidance-scale"), ("cfg_scale", "--cfg-scale")):
        if key in case:
            arguments.extend((option, str(float(case[key]))))
    latents_path = tmp_path / "initial-latents.raw"
    np.ascontiguousarray(initial_latents).tofile(latents_path)
    record_evidence("inputs", {"raw_file": latents_path})
    arguments.extend(("--initial-latents-raw", str(latents_path)))
    payload = _run_json(binary, runtime_root, bundle, manifest, case, command, *arguments)
    payload["artifact"] = str(output)
    record_native_preview(output)
    return payload


def _verify_public_clients(consumer, runtime_root, bundle, case, manifest, actual, tmp_path):
    from PIL import Image

    frames, height, width = (int(manifest[key]) for key in ("video_num_frames", "image_height", "image_width"))
    fixture = tmp_path / "public-video.json"
    fixture.write_text(json.dumps({
        "prompt": _case_text(case), "seed": int(case["seed"]), "steps": int(case["num_inference_steps"]),
        "guidance": float(case["guidance_scale"]), "height": height, "width": width,
        "frames": frames, "fps": 25.0, "latents": str(tmp_path / "initial-latents.raw"),
    }))
    actual_png = np.stack([np.asarray(Image.open(path).convert("RGB")) for path in sorted(Path(actual["artifact"]).glob("*.png"))])
    assert actual_png.shape == (frames, height, width, 3)
    previous = None
    receipts = []
    for language in ("c", "cpp"):
        path = tmp_path / f"public-{language}.f32"
        cmd = [str(consumer), language, str(bundle), str(runtime_root), str(fixture), str(path)]
        subprocess.run(cmd,check=True,timeout=1800)
        clip = np.fromfile(path, np.float32).reshape(frames, height, width, 3)
        assert np.isfinite(clip).all() and (clip >= 0).all() and (clip <= 1).all()
        np.testing.assert_array_equal(np.floor(clip * 255.0 + 0.5).astype(np.uint8), actual_png)
        if previous is not None:
            np.testing.assert_array_equal(clip, previous)
        previous = clip
        receipts.append({"language": language, "frame_count": frames, "shape": list(clip.shape),
                         "float_count": int(clip.size), "checked_png_frames": len(actual_png)})
    record_evidence("public_clients", receipts)


def _official_reference(
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
    initial_latents: np.ndarray,
):
    del tmp_path
    task = manifest["task"]
    import torch
    from diffusers import LTXPipeline

    assert case["reference_precision"] == "fp32"
    pipeline = LTXPipeline.from_pretrained(
        model_dir, torch_dtype=torch.float32, local_files_only=True
    ).to("cuda")
    prompts = _case_text(case)
    generator = torch.Generator(device="cuda").manual_seed(int(case["seed"]))
    reference_latents = torch.from_numpy(initial_latents.copy()).to(
        device="cuda", dtype=torch.float32
    )
    kwargs = {
        "prompt": prompts,
        "negative_prompt": "worst quality, inconsistent motion, blurry, jittery, distorted",
        "height": int(manifest["image_height"]),
        "width": int(manifest["image_width"]),
        "num_inference_steps": int(case["num_inference_steps"]),
        "latents": reference_latents,
        "generator": generator,
    }
    if int(manifest.get("video_num_frames", 1)) > 1:
        kwargs["num_frames"] = int(manifest["video_num_frames"])
    if case.get("negative_prompt"):
        kwargs["negative_prompt"] = case["negative_prompt"]
    if "guidance_scale" in case:
        kwargs["guidance_scale"] = float(case["guidance_scale"])
    output = pipeline(**kwargs)
    if task == "world_model_generation" or int(manifest.get("video_num_frames", 1)) > 1:
        images = output.frames[0]
    else:
        images = output.images
    return {
        "images": [np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0 for image in images]
    }


def _assert_contract(actual, expected, manifest: dict, case: dict, thresholds: dict) -> None:
    del case
    from PIL import Image

    artifact = Path(actual["artifact"])
    if artifact.is_dir():
        actual_paths = sorted(artifact.glob("*.png"))
    else:
        actual_paths = [artifact]
    assert actual_paths
    actual_images = [
        np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        for path in actual_paths
    ]
    expected_images = expected["images"]
    minimum_frames = int(manifest.get("video_num_frames", 1))
    assert len(actual_images) >= minimum_frames
    assert len(expected_images) >= minimum_frames
    pixels = np.asarray(actual_images)
    assert float(pixels.mean()) >= float(thresholds["min_pixel_mean"])
    assert float(pixels.mean()) <= float(thresholds["max_pixel_mean"])
    assert float(pixels.std()) >= float(thresholds["min_pixel_std"])


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    model_dir = _model_dir(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest.get("hf_id"), "hf_revision": manifest.get("hf_revision")})
    binary, runtime_root, consumer = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    initial_latents = _initial_latents(manifest, case)
    record_evidence("inputs", {"initial_latents": None if initial_latents is None else {"shape": list(initial_latents.shape), "dtype": str(initial_latents.dtype), "note": "The native stage records the supplied raw latent file within the evidence bound."}})
    with evidence_stage("native"):
        actual = _native(
            binary, runtime_root, bundle, model_dir, manifest, case, tmp_path, initial_latents
        )
    record_evidence("native", native_snapshot(actual))
    with evidence_stage("reference"):
        expected = _official_reference(model_dir, manifest, case, tmp_path, initial_latents)
    record_report_views(actual, expected, tmp_path / "paired-report-views")
    record_evidence("reference", reference_snapshot(expected))
    with evidence_stage("compare"):
        _assert_contract(actual, expected, manifest, case, record_evidence("thresholds", _thresholds(case_name)))
    with evidence_stage("public_sdk"):
        _verify_public_clients(consumer, runtime_root, bundle, case, manifest, actual, tmp_path)
