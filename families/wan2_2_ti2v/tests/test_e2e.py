# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for wan2_2_ti2v."""

from __future__ import annotations

from tools.e2e_evidence import evidence_stage, record_evidence
from families.wan2_2_ti2v.tests.reporting import (
    native_snapshot, record_native_preview, record_report_views, reference_snapshot,
)

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build

from .frame_accuracy import active_transition_fraction, compare_png_sequences
from .official_reference import generate as generate_official_reference

FAMILY = "wan2_2_ti2v"
TASKS = frozenset({"image_generation", "initial_image_text_to_video"})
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
    name = f"TRTMC_{FAMILY.upper()}_MODEL_DIR"
    explicit = os.environ.get(name)
    if explicit:
        return _required_path(explicit, name)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest.get("hf_revision"),
            local_files_only=True,
        )
    )


def _runtime(manifest: dict) -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    required_gpus = int(manifest["tensor_parallel_size"])
    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= required_gpus, (
        f"selected {FAMILY} E2E requires {required_gpus} GPUs, found {torch.cuda.device_count()}"
    )
    return (binary, runtime_root)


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


def _initial_image(manifest: dict, tmp_path: Path) -> Path:
    """A deterministic initial image of the built size: sky over sea, sand and a low sun."""
    from PIL import Image

    width, height = int(manifest["image_width"]), int(manifest["image_height"])
    y = np.linspace(0.0, 1.0, height, dtype=np.float64)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    horizon = 0.50
    shore = 0.78 + 0.025 * np.sin(2.0 * np.pi * x + 0.4)
    sun_x, sun_y = 0.52, 0.42
    sun_radius = 0.11 * min(width, height)

    # Sunset sky: deep twilight blue at top warming to golden-orange at the horizon.
    sky_t = np.clip(y / horizon, 0.0, 1.0)
    sky = np.stack(
        (
            38.0 + 212.0 * (sky_t**1.3),
            66.0 + 114.0 * (sky_t**1.1),
            128.0 + 30.0 * sky_t - 95.0 * (sky_t**2.0),
        ),
        axis=-1,
    )
    # Soft sunlit sunset clouds across the upper sky.
    cloud = (
        np.exp(-(((y - 0.20) / 0.045) ** 2)) * (0.5 + 0.5 * np.sin(4.5 * np.pi * x + 0.6))
        + 0.8 * np.exp(-(((y - 0.32) / 0.035) ** 2)) * (0.5 + 0.5 * np.cos(3.5 * np.pi * x))
    )
    sky = sky * (1.0 - 0.25 * cloud[..., None]) + np.array([250.0, 185.0, 125.0]) * (
        0.25 * cloud[..., None]
    )
    # Low glowing sun disc and halo above the horizon.
    sun_dist = np.hypot((x - sun_x) * width, (y - sun_y) * height)
    halo = np.exp(-((sun_dist / (sun_radius * 2.4)) ** 2))
    sky = sky + np.array([75.0, 55.0, 20.0]) * halo[..., None]
    sun_disc = np.clip((sun_radius - sun_dist) / 2.0 + 0.5, 0.0, 1.0)
    sky = sky * (1.0 - sun_disc[..., None]) + np.array([255.0, 240.0, 165.0]) * sun_disc[..., None]

    # Calm sea: deep slate-teal ocean with a shimmering sun reflection and rolling wave lines.
    sea_t = np.clip((y - horizon) / np.maximum(shore - horizon, 1e-6), 0.0, 1.0)
    sea = np.stack(
        (
            20.0 + 38.0 * sea_t,
            58.0 + 52.0 * sea_t,
            96.0 + 48.0 * sea_t,
        ),
        axis=-1,
    )
    ripple = 0.55 + 0.45 * np.sin(55.0 * sea_t + 6.0 * np.sin(3.0 * np.pi * x))
    glint_width = 0.045 + 0.08 * sea_t
    glint = np.exp(-(((x - sun_x) / glint_width) ** 2)) * (0.85 - 0.35 * sea_t) * ripple
    sea = sea * (1.0 - 0.85 * glint[..., None]) + np.array([255.0, 205.0, 115.0]) * (
        0.85 * glint[..., None]
    )
    # Visible pale foam wave crests rolling toward the sand.
    wave_crest = sum(
        np.exp(-(((sea_t - pos - 0.015 * np.sin(5.0 * np.pi * x + pos * 7.0)) / 0.018) ** 2))
        for pos in (0.35, 0.62, 0.84)
    )
    wave_crest = np.clip(wave_crest, 0.0, 1.0)
    sea = sea * (1.0 - 0.55 * wave_crest[..., None]) + np.array([235.0, 240.0, 245.0]) * (
        0.55 * wave_crest[..., None]
    )

    # Sandy beach: wet dark sand near the waterline warming to dry golden sand below.
    sand_t = np.clip((y - shore) / np.maximum(1.0 - shore, 1e-6), 0.0, 1.0)
    sand = np.stack(
        (
            135.0 + 75.0 * (sand_t**0.7),
            108.0 + 68.0 * (sand_t**0.7),
            80.0 + 52.0 * (sand_t**0.7),
        ),
        axis=-1,
    )
    # White surf foam edge along the shoreline.
    foam = np.exp(-(((y - shore) / 0.010) ** 2))

    image = np.where(y[..., None] < horizon, sky, np.where(y[..., None] < shore[..., None], sea, sand))
    image = image * (1.0 - 0.8 * foam[..., None]) + np.array([245.0, 247.0, 250.0]) * (
        0.8 * foam[..., None]
    )
    path = tmp_path / "initial-image.png"
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="RGB").save(path)
    record_evidence("inputs", {"initial_image": str(path)})
    return path


def _psnr_uint8(left: Path, right: Path) -> float:
    from PIL import Image

    with Image.open(left) as first, Image.open(right) as second:
        difference = np.asarray(first.convert("RGB"), np.float64) - np.asarray(
            second.convert("RGB"), np.float64
        )
    mse = float(np.mean(difference**2))
    return float("inf") if mse == 0.0 else 10.0 * np.log10(255.0**2 / mse)


def _case_text(case: dict) -> str:
    inputs = case.get("inputs") or {}
    value = str(case.get("prompt") or case.get("test_prompt") or inputs.get("prompt") or "")
    assert value, f"selected {FAMILY} E2E requires a direct prompt"
    return value


def _cosine(left, right) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape and a.size > 0
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    assert denominator > 0.0
    return float(np.dot(a, b) / denominator)


def _centered_correlation(left, right) -> float:
    a = np.asarray(left, dtype=np.float64).reshape(-1)
    b = np.asarray(right, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape and a.size > 0
    centered_a = a - float(a.mean())
    centered_b = b - float(b.mean())
    denominator = float(np.linalg.norm(centered_a) * np.linalg.norm(centered_b))
    if denominator <= np.finfo(np.float64).eps:
        return 1.0 if np.allclose(a, b, atol=1.0e-8, rtol=1.0e-6) else 0.0
    return float(np.clip(np.dot(centered_a, centered_b) / denominator, -1.0, 1.0))


def test_centered_correlation_does_not_treat_a_shared_offset_as_structure() -> None:
    left = np.asarray([100.0, 101.0, 100.0, 101.0])
    right = np.asarray([100.0, 101.0, 101.0, 100.0])
    assert _cosine(left, right) > 0.99
    assert _centered_correlation(left, right) == pytest.approx(0.0)


def test_l0_reference_is_invariant_only(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("TRTMC_REFERENCE_SOURCE_DIR", raising=False)
    _, manifest, case = CASES["wan22-ti2v-5b-l0"]

    assert _official_reference(tmp_path, manifest, case, tmp_path) == {"_invariant_only": True}


def test_model_dir_resolves_the_complete_materialized_snapshot(monkeypatch, tmp_path: Path) -> None:
    import huggingface_hub

    monkeypatch.delenv(f"TRTMC_{FAMILY.upper()}_MODEL_DIR", raising=False)
    calls = []

    def snapshot_download(**options):
        calls.append(options)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    manifest = {"hf_id": "Wan-AI/Wan2.2-TI2V-5B", "hf_revision": "revision"}

    assert _model_dir(manifest) == tmp_path
    assert calls == [
        {
            "repo_id": manifest["hf_id"],
            "revision": manifest["hf_revision"],
            "local_files_only": True,
        }
    ]


def _native(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    model_dir: Path,
    manifest: dict,
    case: dict,
    tmp_path: Path,
    image: Path | None = None,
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
    if image is not None:
        arguments.extend(("--image", str(image)))
    for key, option in (("guidance_scale", "--guidance-scale"), ("cfg_scale", "--cfg-scale")):
        if key in case:
            arguments.extend((option, str(float(case[key]))))
    payload = _run_json(binary, runtime_root, bundle, manifest, case, command, *arguments)
    record_native_preview(output)
    return payload


def _official_reference(
    model_dir: Path, manifest: dict, case: dict, tmp_path: Path, image: Path | None = None
):
    backend = case.get("reference_backend")
    if backend == "invariant_only":
        return {"_invariant_only": True}
    assert backend == "wan_official", f"unsupported Wan2.2 reference backend: {backend!r}"
    return generate_official_reference(
        model_dir,
        tmp_path,
        prompt=_case_text(case),
        height=int(manifest["image_height"]),
        width=int(manifest["image_width"]),
        num_frames=int(manifest["video_num_frames"]),
        num_steps=int(case["num_inference_steps"]),
        guidance_scale=float(case["guidance_scale"]),
        flow_shift=float(case.get("flow_shift", 5.0)),
        seed=int(case["seed"]),
        timeout_s=int(case.get("runtime_timeout_s", 14400)),
        image=image,
        **(
            {"negative_prompt": str(case["negative_prompt"])} if case.get("negative_prompt") else {}
        ),
    )


def _write_semantic_artifacts(
    case: dict, actual_paths: list[Path], expected_paths: list[Path]
) -> None:
    if not case.get("semantic_assessment"):
        return
    output_root = os.environ.get("TRTMC_E2E_ARTIFACT_DIR")
    if not output_root:
        return
    output = Path(output_root) / str(case["name"])
    output.mkdir(parents=True, exist_ok=False)
    assert len(actual_paths) == len(expected_paths) and actual_paths
    sample_count = int(case.get("semantic_samples", 1))
    assert 1 <= sample_count <= min(6, len(actual_paths))
    if sample_count == 1:
        sample_indices = [(len(actual_paths) - 1) // 2]
    elif case.get("initial_image") and len(actual_paths) > sample_count:
        # Frame 0 is the VAE reconstruction of the injected synthetic initial
        # image (already validated by min_first_frame_psnr). Sample only
        # generated frames strictly after frame 0 for semantic assessment.
        sample_indices = [
            round(index * (len(actual_paths) - 1) / sample_count)
            for index in range(1, sample_count + 1)
        ]
    else:
        sample_indices = [
            round(index * (len(actual_paths) - 1) / (sample_count - 1))
            for index in range(sample_count)
        ]
    for source_index in sample_indices:
        for label, source in (
            ("trt", actual_paths[source_index]),
            ("reference", expected_paths[source_index]),
        ):
            shutil.copyfile(source, output / f"{label}-{source_index:03d}.png")
    (output / "metadata.json").write_text(
        json.dumps(
            {
                "family": "wan2_2_ti2v",
                "case": case["name"],
                "frame_count": len(actual_paths),
                "prompt": _case_text(case),
                "sample_count": sample_count,
                "sampled_frame_indices": sample_indices,
                "schema_version": 1,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _frame_stats(paths: list[Path]) -> dict[str, float | int | bool]:
    from PIL import Image

    total = 0.0
    total_squared = 0.0
    element_count = 0
    expected_size: tuple[int, int] | None = None
    dimensions_consistent = True
    for path in paths:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            if expected_size is None:
                expected_size = rgb.size
            dimensions_consistent = dimensions_consistent and rgb.size == expected_size
            pixels = np.asarray(rgb, dtype=np.uint8)
        total += float(pixels.sum(dtype=np.float64))
        total_squared += float(np.square(pixels, dtype=np.float64).sum(dtype=np.float64))
        element_count += int(pixels.size)
    assert element_count and expected_size is not None
    mean_u8 = total / element_count
    variance_u8 = max(total_squared / element_count - mean_u8 * mean_u8, 0.0)
    return {
        "mean": mean_u8 / 255.0,
        "std": variance_u8**0.5 / 255.0,
        "width": expected_size[0],
        "height": expected_size[1],
        "dimensions_consistent": dimensions_consistent,
    }


def _assert_parity(
    actual, expected, manifest: dict, case: dict, thresholds: dict, image: Path | None = None
) -> None:
    assert manifest["task"] in TASKS
    actual_paths = [Path(path) for path in actual["frames"]]
    assert actual_paths and all(path.is_file() for path in actual_paths)
    if image is not None:
        # Image-to-video decodes the clean first latent, so frame 0 is the image through the VAE.
        assert _psnr_uint8(image, actual_paths[0]) >= float(thresholds["min_first_frame_psnr"])
    stats = _frame_stats(actual_paths)
    if "exact_num_frames" in thresholds:
        assert len(actual_paths) == int(thresholds["exact_num_frames"])
    if "exact_video_height" in thresholds:
        assert stats["height"] == int(thresholds["exact_video_height"])
    if "exact_video_width" in thresholds:
        assert stats["width"] == int(thresholds["exact_video_width"])
    assert stats["dimensions_consistent"] is True
    if "min_pixel_mean" in thresholds:
        assert float(stats["mean"]) >= float(thresholds["min_pixel_mean"])
    if "max_pixel_mean" in thresholds:
        assert float(stats["mean"]) <= float(thresholds["max_pixel_mean"])
    if "min_pixel_std" in thresholds:
        assert float(stats["std"]) >= float(thresholds["min_pixel_std"])

    if expected.get("_invariant_only"):
        # Without a reference, the case still rejects a video that never changes.
        if "min_active_transition_fraction" in thresholds:
            assert active_transition_fraction([str(path) for path in actual_paths]) >= float(
                thresholds["min_active_transition_fraction"]
            )
        return

    expected_paths = [Path(path) for path in expected["frame_paths"]]
    if image is not None:
        # The reference must start from the image as well.
        assert _psnr_uint8(image, expected_paths[0]) >= float(thresholds["min_first_frame_psnr"])
    accuracy = compare_png_sequences(
        [str(path) for path in expected_paths],
        [str(path) for path in actual_paths],
    )
    assert accuracy["frame_count"] == float(len(actual_paths))

    # The existing Nightly semantic gate owns visual acceptance. Keep raw pixel
    # parity diagnostic because the native and official diffusion backends do
    # not promise pixel identity.
    if not case.get("semantic_assessment"):
        if "min_cosine_uint8" in thresholds:
            assert accuracy["cosine_uint8"] >= float(thresholds["min_cosine_uint8"])
        if "min_frame_cosine_uint8" in thresholds:
            assert accuracy["minimum_frame_cosine_uint8"] >= float(
                thresholds["min_frame_cosine_uint8"]
            )
        if "max_rmse_uint8" in thresholds:
            assert accuracy["maximum_frame_rmse_uint8"] <= float(thresholds["max_rmse_uint8"])
    if "min_temporal_motion_ratio" in thresholds:
        assert accuracy["temporal_motion_ratio"] >= float(thresholds["min_temporal_motion_ratio"])
        assert accuracy["temporal_motion_ratio"] <= float(thresholds["max_temporal_motion_ratio"])
        assert accuracy["temporal_profile_correlation"] >= float(
            thresholds["min_temporal_profile_correlation"]
        )
    if "min_active_transition_fraction" in thresholds:
        assert accuracy["trt_active_transition_fraction"] >= float(
            thresholds["min_active_transition_fraction"]
        )
        assert accuracy["reference_active_transition_fraction"] >= float(
            thresholds["min_active_transition_fraction"]
        )
    _write_semantic_artifacts(case, actual_paths, expected_paths)


def test_semantic_artifacts_are_paired(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRTMC_E2E_ARTIFACT_DIR", str(tmp_path))
    actual = tmp_path / "actual.png"
    reference = tmp_path / "reference.png"
    actual.write_bytes(b"actual")
    reference.write_bytes(b"reference")
    case = {
        "name": "semantic-probe",
        "prompt": "a test image",
        "semantic_assessment": True,
    }
    _write_semantic_artifacts(
        case,
        [actual],
        [reference],
    )
    output = tmp_path / "semantic-probe"
    assert sorted(path.name for path in output.iterdir()) == [
        "metadata.json",
        "reference-000.png",
        "trt-000.png",
    ]
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "case": "semantic-probe",
        "family": "wan2_2_ti2v",
        "frame_count": 1,
        "prompt": "a test image",
        "sample_count": 1,
        "sampled_frame_indices": [0],
        "schema_version": 1,
    }


def test_semantic_artifacts_reject_unpaired_frames(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TRTMC_E2E_ARTIFACT_DIR", str(tmp_path))
    actual = tmp_path / "actual.png"
    actual.write_bytes(b"actual")
    case = {
        "name": "unpaired-semantic-probe",
        "prompt": "a test image",
        "semantic_assessment": True,
    }

    with pytest.raises(AssertionError):
        _write_semantic_artifacts(case, [actual], [])


def test_i2v_semantic_artifacts_skip_conditioning_frame_zero(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("TRTMC_E2E_ARTIFACT_DIR", str(tmp_path))
    actual = tmp_path / "actual.png"
    reference = tmp_path / "reference.png"
    actual.write_bytes(b"actual")
    reference.write_bytes(b"reference")

    i2v_case = {
        "name": "i2v-semantic-probe",
        "prompt": "sun setting over sea",
        "initial_image": True,
        "semantic_assessment": True,
        "semantic_samples": 6,
    }
    _write_semantic_artifacts(i2v_case, [actual] * 121, [reference] * 121)
    i2v_meta = json.loads((tmp_path / "i2v-semantic-probe/metadata.json").read_text())
    assert i2v_meta["sampled_frame_indices"] == [20, 40, 60, 80, 100, 120]
    assert i2v_meta["sample_count"] == 6
    assert not (tmp_path / "i2v-semantic-probe/trt-000.png").exists()

    t2v_case = {
        "name": "t2v-semantic-probe",
        "prompt": "boxing cats",
        "semantic_assessment": True,
        "semantic_samples": 6,
    }
    _write_semantic_artifacts(t2v_case, [actual] * 121, [reference] * 121)
    t2v_meta = json.loads((tmp_path / "t2v-semantic-probe/metadata.json").read_text())
    assert t2v_meta["sampled_frame_indices"] == [0, 24, 48, 72, 96, 120]


def test_initial_image_renders_distinct_sky_sun_sea_and_sand(tmp_path: Path) -> None:
    from PIL import Image

    for name, width, height in (("portrait", 704, 1280), ("l0", 672, 384)):
        out = tmp_path / name
        out.mkdir()
        path = _initial_image({"image_width": width, "image_height": height}, out)
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
        assert rgb.shape == (height, width, 3)
        # Upper sky is bluish, sun center is bright warm yellow, sea is bluer than sand.
        sky_top = rgb[int(0.08 * height), width // 2]
        sun_center = rgb[int(0.42 * height), int(0.52 * width)]
        sea_mid = rgb[int(0.60 * height), int(0.15 * width)]
        sand_bot = rgb[int(0.92 * height), width // 2]
        assert sky_top[2] > sky_top[0]
        assert sun_center[0] > 230 and sun_center[1] > 210
        assert sea_mid[2] > sea_mid[0]
        assert sand_bot[0] > sand_bot[2]


def _l0_image_to_video(tmp_path: Path):
    from PIL import Image

    _, manifest, case = CASES["wan22-ti2v-5b-i2v-l0"]
    height, width = int(manifest["image_height"]), int(manifest["image_width"])
    ramp = np.linspace(40, 200, width)[None, :, None]
    first = np.broadcast_to(ramp, (height, width, 3)).astype(np.int16)
    image = tmp_path / "image.png"
    Image.fromarray(first.astype(np.uint8)).save(image)
    return manifest, case, _thresholds("wan22-ti2v-5b-i2v-l0"), first, image


def _frames(root: Path, first: np.ndarray, step: int, name: str = "frame-{:06d}.png") -> list[str]:
    """Five frames that start from ``first`` and brighten by ``step`` levels a frame."""
    from PIL import Image

    root.mkdir()
    paths = []
    for index in range(5):
        path = root / name.format(index)
        Image.fromarray(np.clip(first + step * index, 0, 255).astype(np.uint8)).save(path)
        paths.append(str(path))
    return paths


def test_l0_image_to_video_rejects_a_video_that_never_changes(tmp_path: Path) -> None:
    manifest, case, thresholds, first, image = _l0_image_to_video(tmp_path)
    expected = {"_invariant_only": True}

    moving = {"frames": _frames(tmp_path / "moving", first, 2)}
    _assert_parity(moving, expected, manifest, case, thresholds, image)
    frozen = {"frames": _frames(tmp_path / "frozen", first, 0)}
    with pytest.raises(AssertionError):
        _assert_parity(frozen, expected, manifest, case, thresholds, image)


def test_image_to_video_reference_must_start_from_the_image(tmp_path: Path) -> None:
    from PIL import Image

    manifest, case, thresholds, first, image = _l0_image_to_video(tmp_path)
    actual = {"frames": _frames(tmp_path / "native", first, 2)}
    expected = {"frame_paths": _frames(tmp_path / "reference", first, 2, "frame_{:04d}.png")}

    _assert_parity(actual, expected, manifest, case, thresholds, image)
    Image.fromarray(np.zeros(first.shape, dtype=np.uint8)).save(expected["frame_paths"][0])
    with pytest.raises(AssertionError):
        _assert_parity(actual, expected, manifest, case, thresholds, image)


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": CASES[case_name][-1]})
    model_dir = _model_dir(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest.get("hf_id"), "hf_revision": manifest.get("hf_revision")})
    binary, runtime_root = _runtime(manifest)
    bundle = tmp_path / manifest["bundle"]
    image = _initial_image(manifest, tmp_path) if case.get("initial_image") else None
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, model_dir, manifest, case, tmp_path, image)
    record_evidence("native", native_snapshot(actual))
    with evidence_stage("reference"):
        expected = _official_reference(model_dir, manifest, case, tmp_path, image)
    record_report_views(actual, expected, tmp_path / "paired-report-views")
    record_evidence("reference", reference_snapshot(expected))
    with evidence_stage("compare"):
        _assert_parity(
            actual,
            expected,
            manifest,
            case,
            record_evidence("thresholds", _thresholds(case_name)),
            image,
        )
