# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, and official-reference E2E for detr."""

from __future__ import annotations

from families.birefnet.tests.reporting import record_mask_views

from tools.e2e_evidence import evidence_stage, record_evidence, record_reference_comparison

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build

FAMILY = "birefnet"
TASKS = frozenset({"image_to_semantic_segmentation"})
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
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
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


def _asset(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset does not exist: {path}"
    return path


def _native(binary: Path, runtime_root: Path, bundle: Path, case: dict) -> dict:
    return _run_json(
        binary,
        runtime_root,
        bundle,
        case,
        "segment",
        "--image",
        str(_asset(case["test_image"])),
    )


def _official_reference(model_dir: Path, case: dict):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForImageSegmentation

    image = Image.open(_asset(case["test_image"])).convert("RGB")
    model = AutoModelForImageSegmentation.from_pretrained(
        str(model_dir), trust_remote_code=True
    ).eval()
    size = int(case["input_size"])
    resized = np.asarray(image.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    pixels = ((resized - mean) / std).transpose(2, 0, 1)[None]
    with torch.no_grad():
        outputs = model(torch.from_numpy(pixels))
    logits = outputs[-1]
    while isinstance(logits, (list, tuple)):
        logits = logits[-1]
    probability = torch.sigmoid(logits)[0, 0].numpy()
    # The native side returns its mask at the source resolution, so the
    # reference is resampled the same way rather than compared on the square.
    coarse = (probability > 0.5).astype(np.int32)
    rows = (np.arange(image.height) * size // image.height).clip(0, size - 1)
    columns = (np.arange(image.width) * size // image.width).clip(0, size - 1)
    return coarse[rows[:, None], columns[None, :]]


def _assert_parity(actual: dict, expected, case: dict) -> None:
    import numpy as np

    mask = actual.get("mask")
    assert mask, "native birefnet returned no mask"
    # The segment command reports plain height/width, not image_height.
    height = int(actual["height"])
    width = int(actual["width"])
    assert height > 0 and width > 0
    native = np.asarray(mask, dtype=np.int32).reshape(height, width)
    assert native.shape == expected.shape, (
        f"mask shape mismatch: native={native.shape} reference={expected.shape}"
    )
    assert set(np.unique(native)).issubset({0, 1}), "mask holds ids outside {0, 1}"
    intersection = int(((native == 1) & (expected == 1)).sum())
    union = int(((native == 1) | (expected == 1)).sum())
    iou = intersection / union if union else 1.0
    floor = float(case["min_mask_iou"])
    assert iou >= floor, f"mask IoU {iou:.4f} is below the gate {floor}"
    record_evidence("thresholds", {"min_mask_iou": floor})
    record_reference_comparison(
        "Foreground mask IoU",
        actual,
        {"mask": expected},
        [
            {
                "name": "mask_iou",
                "scope": "independent_reference",
                "actual": iou,
                "operator": ">=",
                "expected": floor,
                "passed": iou >= floor,
            },
        ],
    )


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    _, manifest, case = CASES[case_name]
    record_evidence(
        "inputs", {"manifest": manifest, "case": case, "image": TEST_ROOT / case["test_image"]}
    )
    record_evidence("thresholds", {"min_mask_iou": case.get("min_mask_iou")})
    model_dir = _model_dir(manifest)
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(model_dir),
            "hf_id": manifest.get("hf_id"),
            "hf_revision": manifest.get("hf_revision"),
        },
    )
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
    with evidence_stage("native"):
        actual = _native(binary, runtime_root, bundle, case)
    record_evidence("native", actual)
    with evidence_stage("reference"):
        expected = _official_reference(model_dir, case)
    record_evidence("reference", {"mask": expected})
    record_mask_views(actual, expected, tmp_path / "mask-views")
    with evidence_stage("compare"):
        _assert_parity(actual, expected, case)

    # Both public consumers read the same pixels and retain their result after model release.
    import numpy as np
    from PIL import Image

    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    rgb = np.asarray(Image.open(_asset(case["test_image"])).convert("RGB"), dtype=np.float32) / 255
    raw = tmp_path / "sdk-input.f32"
    rgb.tofile(raw)
    height, width = rgb.shape[:2]
    maps = []
    for language in ("c", "cpp"):
        labels = tmp_path / f"sdk-{language}-labels.i32"
        command = [
            str(native_build / f"test_birefnet_sdk_{language}"), str(bundle), str(runtime_root),
            str(raw), str(height), str(width), str(labels),
        ]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=600)
        mask = np.fromfile(labels, dtype=np.int32)
        _assert_parity({"height": height, "width": width, "mask": mask.tolist()}, expected, case)
        maps.append(mask)
    np.testing.assert_array_equal(maps[0], maps[1])
