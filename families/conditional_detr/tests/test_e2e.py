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

FAMILY = "conditional_detr"
TASKS = frozenset({"image_to_boxes"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((TEST_ROOT / "manifests/fashion-object-detection.json").read_text())
(CASE,) = MANIFEST["testcases"]
CASE_NAME = CASE["name"]


def _values(options):
    return {value.strip() for item in options or [] for value in item.split(",") if value.strip()}


def _selection(config):
    models = _values(config.getoption("--e2e-model", default=[]))
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            name
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (name := line.strip()) and not name.startswith("#")
        )
    cases = _values(config.getoption("--e2e-testcase", default=[]))
    return models, cases


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selection(metafunc.config)
    own_names = {FAMILY, MANIFEST["name"], CASE_NAME}
    selected = (not models or bool(own_names & models)) and (not cases or CASE_NAME in cases)
    if not selected and own_names & models:
        raise pytest.UsageError(f"Selection for {FAMILY} must include testcase {CASE_NAME}")
    params = [CASE_NAME] if selected and (models or cases) else []
    metafunc.parametrize("case_name", params)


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


def test_testcase_selection_matches_a_collected_case(request):
    models, cases = _selection(request.config)
    if cases and not models:
        names = {
            item.callspec.params["case_name"]
            for item in request.session.items
            if (getattr(item, "originalname", None) or "").endswith("e2e")
            and "case_name" in getattr(getattr(item, "callspec", None), "params", {})
        }
        assert cases <= names, f"Unknown E2E testcase selection: {sorted(cases - names)}"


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


def _compare(native, reference):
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
                    f"iou_{index}", "Box IoU", _iou(candidate["box"], target["box"]), ">=", 0.95
                ),
                _check(
                    f"score_{index}",
                    "Absolute score error",
                    abs(candidate["score"] - target["score"]),
                    "<=",
                    0.03,
                ),
            )
        )
    return checks


@pytest.mark.gpu
def test_official_checkpoint_e2e(case_name, tmp_path):
    from huggingface_hub import snapshot_download
    from PIL import Image

    assert case_name == CASE_NAME
    model_dir = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    bundle = tmp_path / MANIFEST["bundle"]
    image_path = TEST_ROOT / CASE["test_image"]
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    record_evidence("inputs", {"image": image_path})
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}
    )
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model_dir,
                output_path=bundle,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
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
        checks = _compare(native, reference)
        for language, detections in sdk.items():
            record_evidence(f"sdk_{language}", detections)
            for check in _compare(detections, reference):
                check["name"] = f"{language}_{check['name']}"
                check["label"] = f"SDK {language} — {check['label']}"
                checks.append(check)
        record_evidence(
            "reference_comparison",
            {
                "label": "Fashion Object Detection",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_overlay,
                "reference": reference_overlay,
                "checks": checks,
            },
        )
        assert all(check["passed"] for check in checks), checks
