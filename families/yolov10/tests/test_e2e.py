# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native runtime, and PyTorch reference proof for YOLOv10."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence
from families.yolov10.tests.reporting import begin_detection_operation, record_detection_views


FAMILY = "yolov10"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


def _cases() -> dict[str, tuple[dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] == "image_to_boxes"
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (manifest, case)
    assert result
    return result


CASES = _cases()


def _selection(config) -> set[str]:
    selected = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for raw in config.getoption(option, default=[]) or []:
            selected.update(value.strip() for value in str(raw).split(",") if value.strip())
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        selected.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return selected


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    selected = _selection(metafunc.config)
    names = [
        name
        for name, (manifest, _) in CASES.items()
        if not selected or selected & {FAMILY, name, manifest["name"]}
    ]
    if not selected:
        names = [
            pytest.param(
                name,
                marks=pytest.mark.skip(reason="real YOLOv10 E2E requires explicit selection"),
                id=name,
            )
            for name in names
        ]
    metafunc.parametrize("case_name", names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected YOLOv10 E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected YOLOv10 E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get("TRTMC_YOLOV10_MODEL_DIR")
    if explicit:
        return _required_path(explicit, "TRTMC_YOLOV10_MODEL_DIR")
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )


def _asset(case: dict) -> Path:
    path = TEST_ROOT / str(case["test_image"])
    assert path.is_file(), f"selected YOLOv10 E2E image is missing: {path}"
    record_evidence("inputs", {"image": path})
    return path


def _record_reference_boxes(rows, scale: float, pad_x: float, pad_y: float) -> dict | None:
    if not evidence_enabled():
        return
    try:
        reference = {
            "boxes": [
                (float(row[axis]) - (pad_x if axis % 2 == 0 else pad_y)) / scale
                for row in rows
                for axis in range(4)
            ],
            "scores": [float(row[4]) for row in rows],
            "classes": [int(row[5]) for row in rows],
        }
        record_evidence("reference", reference)
        return reference
    except Exception as error:
        record_evidence("reference_preview", {"error": f"{type(error).__name__}: {error}"})


def _assert_matches_reference(actual: dict, kept: list, scale: float, pad_x: float, pad_y: float) -> None:
    """The original native-vs-PyTorch oracle, applied unchanged to every path."""
    assert kept, "the reference found nothing above the threshold to compare against"
    assert len(actual["scores"]) == len(kept), (
        f"engine returned {len(actual['scores'])} detections, reference {len(kept)}"
    )
    for index, row in enumerate(kept):
        assert int(actual["classes"][index]) == int(row[5])
        assert abs(float(actual["scores"][index]) - float(row[4])) < 5e-3
        for axis in range(4):
            # Each path reports original-image pixels, so the reference box has
            # to come back out of the letterbox before they can be compared.
            reference_pixel = (float(row[axis]) - (pad_x if axis % 2 == 0 else pad_y)) / scale
            assert abs(float(actual["boxes"][index * 4 + axis]) - reference_pixel) < 1.0


def _box_iou(left, right) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    union = (
        (left[2] - left[0]) * (left[3] - left[1])
        + (right[2] - right[0]) * (right[3] - right[1])
        - width * height
    )
    return width * height / union if union > 0.0 else 0.0


def _assert_fp8_matches_reference(
    actual: dict, expected, scale: float, pad_x: float, pad_y: float, case: dict
) -> None:
    """Task-level oracle for the FP8 build, which cannot meet the fp16 bounds.

    FP8 moves scores by about 0.005 and boxes by about a pixel here, so each
    engine detection must match a reference detection of the same class with a
    tight box IoU and score error, and every reference detection clear of the
    0.25 threshold must be found. Detections within the near-tie margin of the
    threshold may appear or vanish. Under-scaled activation scales (x0.1 to
    x0.3) lose the detection or add a duplicate box and fail this check.
    """
    threshold = 0.25
    margin = float(case["fp8_near_tie_margin"])
    min_iou = float(case["fp8_min_box_iou"])
    max_score_error = float(case["fp8_max_score_error"])
    reference = [
        (
            [(float(row[axis]) - (pad_x if axis % 2 == 0 else pad_y)) / scale for axis in range(4)],
            float(row[4]),
            int(row[5]),
        )
        for row in expected
        if float(row[4]) >= threshold - margin
    ]
    assert any(score >= threshold + margin for _, score, _ in reference), (
        "the reference found nothing clear of the threshold to compare against"
    )
    scores = [float(value) for value in actual["scores"]]
    matched = set()
    for index in sorted(range(len(scores)), key=lambda item: -scores[item]):
        box = [float(value) for value in actual["boxes"][index * 4 : index * 4 + 4]]
        label = int(actual["classes"][index])
        best, best_iou = None, 0.0
        for candidate, (ref_box, _, ref_label) in enumerate(reference):
            if candidate in matched or ref_label != label:
                continue
            iou = _box_iou(box, ref_box)
            if iou > best_iou:
                best, best_iou = candidate, iou
        if best is None or best_iou < 0.5:
            assert scores[index] < threshold + margin, (
                f"FP8 detection class={label} score={scores[index]:.3f} has no reference match"
            )
            continue
        assert best_iou >= min_iou, f"FP8 box IoU {best_iou:.4f} < {min_iou}"
        error = abs(scores[index] - reference[best][1])
        assert error <= max_score_error, f"FP8 score error {error:.4f} > {max_score_error}"
        matched.add(best)
    for candidate, (_, score, label) in enumerate(reference):
        assert candidate in matched or score < threshold + margin, (
            f"FP8 engine missed reference class={label} score={score:.3f}"
        )


def _sdk_detections(runtime_root: Path, bundle: Path, image: Path, tmp_path: Path) -> list[dict]:
    """Run the public C and C++ consumers on the reference's own decoded pixels."""
    begin_detection_operation(image, "SDK setup")
    from PIL import Image

    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    pixels = np.asarray(Image.open(image).convert("RGB"), dtype=np.float32) / np.float32(255.0)
    raw = tmp_path / "sdk-input.rgb.f32"
    np.ascontiguousarray(pixels).tofile(raw)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    outputs = []
    for language in ("c", "cpp"):
        operation = "SDK C" if language == "c" else "SDK C++"
        begin_detection_operation(image, operation)
        consumer = native_build / f"test_yolov10_sdk_{language}"
        assert consumer.is_file(), f"build the family-owned SDK consumer: {consumer.name}"
        completed = subprocess.run(
            [
                str(consumer),
                str(bundle),
                str(runtime_root),
                str(raw),
                str(pixels.shape[0]),
                str(pixels.shape[1]),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        record_evidence(f"sdk_{language}_process", {"argv": completed.args, "stdout": completed.stdout, "stderr": completed.stderr})
        payloads = [line for line in completed.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, f"the {language} consumer must print one result"
        result = json.loads(payloads[0])
        record_evidence("native", result)
        record_detection_views(result, None, image, tmp_path / "sdk-detection-views",
                               sample_index=1 if language == "c" else 2, operation=operation)
        assert result["task"] == "image_to_boxes"
        assert (result["image_height"], result["image_width"]) == pixels.shape[:2]
        outputs.append(result)
    # Same pixels, same bundle, same runtime: the two public bindings agree exactly.
    assert outputs[0] == outputs[1], "the C and C++ SDK consumers disagree"
    return outputs


def test_official_checkpoint_e2e(case_name: str, tmp_path: Path) -> None:
    manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "detection_format",
        {"boxes": "flattened XYXY in original-image pixels", "native_boxes": "clamped to image bounds by the runtime", "reference_boxes": "unclamped inverse-letterbox pixels used by the original comparison", "classes": "recorded numeric class IDs"},
    )
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    model_dir = _model_dir(manifest)
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=int(manifest["max_sequence_length"]),
                tensor_parallel_size=int(manifest["tensor_parallel_size"]),
                quantization=manifest.get("quantization"),
            )
        )
    image = _asset(case)
    begin_detection_operation(image, "CLI")
    with evidence_stage("native"):
        completed = subprocess.run(
            [
                str(binary),
                "detect",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--image",
                str(image),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=600,
        )
        record_evidence("native_process", {"argv": completed.args, "stdout": completed.stdout, "stderr": completed.stderr})
        actual = json.loads(completed.stdout)

    record_evidence("native", actual)
    record_detection_views(actual, None, image, tmp_path / "detection-views")

    with evidence_stage("reference"):
        record_evidence("checkpoint", {"configuration": json.loads((model_dir / "config.json").read_text())})
        reference_output = tmp_path / "reference.npz"
        subprocess.run(
            [sys.executable, str(TEST_ROOT / "reference/e2e.py"),
             str(model_dir), str(image), str(reference_output)],
            check=True, timeout=600,
            env={**os.environ, "PYTHONPATH": str(TEST_ROOT.parents[2]) + os.pathsep + os.environ.get("PYTHONPATH", "")},
        )
        with np.load(reference_output, allow_pickle=False) as result:
            expected = result["expected"]
            scale, pad_x, pad_y = (float(result[name]) for name in ("scale", "pad_x", "pad_y"))

    record_evidence("reference_raw", {"detections": expected, "coordinate_space": "letterboxed-image pixels", "scale": scale, "pad_x": pad_x, "pad_y": pad_y})
    threshold = 0.25
    kept = [row for row in expected if float(row[4]) >= threshold]
    if manifest.get("quantization"):
        preview_rows = [row for row in expected if float(row[4]) >= threshold - float(case["fp8_near_tie_margin"])]
        record_evidence(
            "thresholds",
            {
                "reference_score_min": threshold,
                "near_tie_margin": case["fp8_near_tie_margin"],
                "box_iou_min": case["fp8_min_box_iou"],
                "score_absolute_error_max": case["fp8_max_score_error"],
            },
        )

        def compare(result: dict) -> None:
            _assert_fp8_matches_reference(result, expected, scale, pad_x, pad_y, case)

    else:
        preview_rows = kept
        record_evidence("thresholds", {"reference_score_min": threshold, "detection_count_equal": True, "class_ids_equal": True, "score_absolute_error_lt": 5e-3, "box_coordinate_error_pixels_lt": 1.0})

        def compare(result: dict) -> None:
            _assert_matches_reference(result, kept, scale, pad_x, pad_y)

    reference = _record_reference_boxes(preview_rows, scale, pad_x, pad_y)
    record_detection_views(actual, reference, image, tmp_path / "detection-views")
    with evidence_stage("compare"):
        compare(actual)
    # The public SDK reads the same pixels the reference decoded, so it is held to
    # the same oracle; the CLI's own JPEG decoder is not claimed bitwise equal.
    with evidence_stage("sdk"):
        for sample_index, sdk in enumerate(_sdk_detections(runtime_root, bundle, image, tmp_path), start=1):
            operation = "SDK C" if sample_index == 1 else "SDK C++"
            begin_detection_operation(image, operation)
            record_evidence("native", sdk)
            record_evidence("reference", reference)
            record_detection_views(sdk, reference, image, tmp_path / "sdk-detection-views",
                                   sample_index=sample_index, operation=operation)
            compare(sdk)
