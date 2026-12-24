# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check native Fashion Object Detection against the published checkpoint."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

from .reference import reference_detections
from .selection import selection

FAMILY = "conditional_detr"
TASKS = frozenset({"image_to_boxes"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text()) for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
CASE_NAME = "fashion-object-detection"
MIN_IOU = 0.95
MAX_SCORE_DIFF = 0.03


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = selection(metafunc.config)
    own_names = {FAMILY} | {manifest["name"] for manifest in MANIFESTS} | set(CASES)
    selected = [
        name
        for name, (manifest, _) in sorted(CASES.items())
        if (not models or bool(models & {FAMILY, manifest["name"], name}))
        and (not cases or name in cases)
    ]
    if not selected and own_names & models:
        raise pytest.UsageError(
            f"Selection for {FAMILY} must include a testcase of {sorted(CASES)}"
        )
    metafunc.parametrize("case_name", selected if models or cases else [])


def test_other_model_selection_excludes_this_family():
    options = {"--e2e-model": ["detr"], "--e2e-testcase": [CASE_NAME]}
    parameters = {}
    metafunc = SimpleNamespace(
        fixturenames=["case_name"],
        config=SimpleNamespace(getoption=lambda name, default=None: options.get(name, default)),
        parametrize=parameters.__setitem__,
    )
    pytest_generate_tests(metafunc)
    assert parameters == {"case_name": []}


def test_collection_prefers_case_names_and_accepts_sibling_ids(tmp_path):
    from .conftest import pytest_collection_modifyitems

    model_file = tmp_path / "models.txt"
    model_file.write_text("# No model filters\n", encoding="utf-8")
    options = {"--e2e-models-file": str(model_file), "--e2e-testcase": ["requested"]}
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    item = SimpleNamespace(
        originalname="test_other_e2e",
        callspec=SimpleNamespace(id="requested", params={"case_name": "actual"}),
    )
    with pytest.raises(pytest.UsageError, match="requested"):
        pytest_collection_modifyitems(config, [item])

    item.callspec.params = {"manifest": {}}
    pytest_collection_modifyitems(config, [item])


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"Selected {FAMILY} E2E requires {name}"
    path = Path(value)
    assert path.exists(), f"{name} does not exist: {path}"
    return path


def _native_detections(binary, runtime_root, bundle, image_path):
    completed = subprocess.run(
        [
            str(binary),
            "detect",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--image",
            str(image_path),
        ],
        capture_output=True,
        check=False,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    return _parse_detections(completed.stdout)


def _parse_detections(stdout):
    output = json.loads(stdout)
    assert len(output["boxes"]) == 4 * len(output["classes"]) == 4 * len(output["scores"])
    detections = [
        {"score": score, "class_id": label, "box": output["boxes"][index * 4 : index * 4 + 4]}
        for index, (score, label) in enumerate(
            zip(output["scores"], output["classes"], strict=True)
        )
    ]
    return detections, (output["image_width"], output["image_height"])


def _sdk_detections(native_build, runtime_root, bundle, image, tmp_path):
    raw = tmp_path / "sdk-input.rgb.f32"
    pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    pixels.tofile(raw)
    results = {}
    for language in ("c", "cpp"):
        binary = native_build / f"test_conditional_detr_sdk_{language}"
        assert binary.is_file(), f"Selected {FAMILY} E2E needs {binary.name}"
        completed = subprocess.run(
            [
                str(binary),
                str(bundle),
                str(runtime_root),
                str(raw),
                str(image.height),
                str(image.width),
            ],
            capture_output=True,
            check=False,
            text=True,
            timeout=300,
        )
        assert completed.returncode == 0, completed.stderr
        detections, size = _parse_detections(completed.stdout)
        assert size == image.size
        results[language] = detections
    return results


def _overlay(image, detections, labels, path):
    from PIL import ImageDraw

    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        draw.rectangle((x1, y1, x2, y2), outline="#00ff8c", width=3)
        label = labels[detection["class_id"]]
        draw.text(
            (max(0, x1), max(0, y1 - 15)),
            f"{label} {detection['score']:.2f}",
            fill="black",
            stroke_width=2,
            stroke_fill="white",
        )
    annotated.save(path)


def _check(name, label, actual, operator, expected):
    if operator == "==":
        passed = actual == expected
    elif operator == ">=":
        passed = actual >= expected
    else:
        passed = actual <= expected
    return {
        "name": name,
        "label": label,
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": passed,
        "scope": "independent_reference",
    }


def _iou(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    intersection = np.maximum(np.minimum(left[2:], right[2:]) - np.maximum(left[:2], right[:2]), 0)
    union = np.prod(left[2:] - left[:2]) + np.prod(right[2:] - right[:2]) - intersection.prod()
    return float(intersection.prod() / union) if union > 0 else 0.0


def _compare(native, reference, min_iou=MIN_IOU, max_score_diff=MAX_SCORE_DIFF):
    checks = [_check("count", "Detection count", len(native), "==", len(reference))]
    remaining = set(range(len(reference)))
    for index, candidate in enumerate(native):
        matches = [
            other
            for other in sorted(remaining)
            if reference[other]["class_id"] == candidate["class_id"]
        ]
        checks.append(_check(f"label_{index}", "Same-class match", int(bool(matches)), "==", 1))
        if not matches:
            continue
        best = max(matches, key=lambda other: _iou(candidate["box"], reference[other]["box"]))
        target = reference[best]
        remaining.remove(best)
        checks.extend(
            (
                _check(
                    f"iou_{index}", "Box IoU", _iou(candidate["box"], target["box"]), ">=", min_iou
                ),
                _check(
                    f"score_{index}",
                    "Absolute score error",
                    abs(candidate["score"] - target["score"]),
                    "<=",
                    max_score_diff,
                ),
            )
        )
    return checks


@pytest.mark.gpu
def test_official_checkpoint_e2e(case_name, tmp_path):
    from huggingface_hub import snapshot_download
    from PIL import Image

    manifest, case = CASES[case_name]
    model_dir = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    bundle = tmp_path / manifest["bundle"]
    image_path = TEST_ROOT / case["test_image"]
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    record_evidence("inputs", {"image": image_path})
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                quantization=manifest.get("quantization"),
            )
        )
    with evidence_stage("native"):
        native, image_size = _native_detections(binary, runtime_root, bundle, image_path)
        assert image_size == image.size
        sdk = _sdk_detections(native_build, runtime_root, bundle, image, tmp_path)
    with evidence_stage("reference"):
        reference, labels = reference_detections(model_dir, image, "cpu")
        assert {labels[detection["class_id"]] for detection in reference} >= {"top", "bottom"}
    with evidence_stage("comparison"):
        native_overlay = tmp_path / "native.png"
        reference_overlay = tmp_path / "reference.png"
        _overlay(image, native, labels, native_overlay)
        _overlay(image, reference, labels, reference_overlay)
        record_evidence("native", {"detections": native})
        record_evidence("reference", {"detections": reference})
        record_evidence(
            "views",
            [
                {"title": "Sample 1 / native", "image": native_overlay},
                {"title": "Sample 1 / reference", "image": reference_overlay},
            ],
        )
        bounds = {
            "min_iou": case.get("min_iou", MIN_IOU),
            "max_score_diff": case.get("max_score_diff", MAX_SCORE_DIFF),
        }
        checks = _compare(native, reference, **bounds)
        for language, detections in sdk.items():
            record_evidence(f"sdk_{language}", detections)
            for check in _compare(detections, reference, **bounds):
                check["name"] = f"{language}_{check['name']}"
                check["label"] = f"SDK {language} — {check['label']}"
                checks.append(check)
        record_evidence(
            "reference_comparison",
            {
                "label": f"Fashion Object Detection ({case_name})",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_overlay,
                "reference": reference_overlay,
                "checks": checks,
            },
        )
        assert all(check["passed"] for check in checks), checks
