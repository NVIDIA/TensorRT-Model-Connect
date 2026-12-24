# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check native LW-DETR against the published Hugging Face checkpoint."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from families.lw_detr.checkpoint import SCORE_THRESHOLD, TOP_K
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

from .reference import reference_detections
from .selection import selection

FAMILY = "lw_detr"
TASKS = frozenset({"image_to_boxes"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text()) for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
CASE_NAME = "lwdetr-small-60e-coco"
# Calibrated on GB300 (FP32, TRT 11.5): healthy CLI/C-SDK/C++-SDK runs (n=3 on test_img.jpeg)
# measure IoU 0.998959-0.999183 and |score_diff| 0.000641-0.000903; negative controls
# (flipped/cropped inputs, n=2) drop to IoU 0.184679-0.444602.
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
        raise pytest.UsageError(f"Selection for {FAMILY} must include a testcase of {sorted(CASES)}")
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


def test_collection_validates_lw_detr_and_ignores_other_families(tmp_path):
    from .conftest import pytest_collection_modifyitems

    model_file = tmp_path / "models.txt"
    model_file.write_text("# No model filters\n", encoding="utf-8")
    options = {"--e2e-models-file": str(model_file), "--e2e-testcase": ["requested"]}
    config = SimpleNamespace(getoption=lambda name, default=None: options.get(name, default))
    own_item = SimpleNamespace(
        originalname="test_official_checkpoint_e2e",
        path=TEST_ROOT / "test_e2e.py",
        callspec=SimpleNamespace(id="requested", params={"case_name": "actual"}),
    )
    with pytest.raises(pytest.UsageError, match="requested"):
        pytest_collection_modifyitems(config, [own_item])

    # Items belonging to another family leave cross-family collection untouched
    sibling_item = SimpleNamespace(
        originalname="test_other_e2e",
        path=TEST_ROOT.parent.parent / "detr/tests/test_e2e.py",
        callspec=SimpleNamespace(id="requested", params={"manifest": {}}),
    )
    pytest_collection_modifyitems(config, [sibling_item])

    # Unrelated parameter ID on an LW-DETR item must not satisfy testcase-only selection
    unrelated = SimpleNamespace(
        originalname="test_other_e2e",
        path=TEST_ROOT / "test_e2e.py",
        callspec=SimpleNamespace(id="requested", params={"foo": "bar"}),
    )
    with pytest.raises(pytest.UsageError, match="requested"):
        pytest_collection_modifyitems(config, [unrelated])

    # Host-only selection with explicit --e2e-model lw_detr and bad --e2e-testcase must fail
    bad_options = {"--e2e-model": [FAMILY], "--e2e-testcase": ["typo"]}
    bad_config = SimpleNamespace(getoption=lambda name, default=None: bad_options.get(name, default))
    with pytest.raises(pytest.UsageError, match=CASE_NAME):
        pytest_collection_modifyitems(bad_config, [])


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"Selected {FAMILY} E2E requires {name}"
    path = Path(value)
    assert path.exists(), f"{name} does not exist: {path}"
    return path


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


def _sdk_detections(native_build, runtime_root, bundle, image, tmp_path):
    raw = tmp_path / "sdk-input.rgb.f32"
    pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    pixels.tofile(raw)
    results = {}
    for language in ("c", "cpp"):
        binary = native_build / f"test_lw_detr_sdk_{language}"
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


def _summary(detections, labels):
    if not detections:
        return "0 detections"
    parts = [
        f"{labels[d['class_id']]} ({d['score']:.3f}) "
        f"[{d['box'][0]:.1f}, {d['box'][1]:.1f}, {d['box'][2]:.1f}, {d['box'][3]:.1f}]"
        for d in detections
    ]
    return f"{len(detections)} detections: " + "; ".join(parts)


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
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    inter = np.maximum(np.minimum(left[2:], right[2:]) - np.maximum(left[:2], right[:2]), 0.0)
    inter_area = float(inter[0] * inter[1])
    left_area = max(0.0, float((left[2] - left[0]) * (left[3] - left[1])))
    right_area = max(0.0, float((right[2] - right[0]) * (right[3] - right[1])))
    union = left_area + right_area - inter_area
    return float(inter_area / union) if union > 0.0 else 0.0


def _bipartite_match(native, reference, *, min_iou=MIN_IOU, max_score_diff=MAX_SCORE_DIFF):
    """Find a maximum-cardinality one-to-one matching satisfying class, IoU, and score bounds."""
    adj = []
    for cand in native:
        edges = [
            ref_idx
            for ref_idx, target in enumerate(reference)
            if cand["class_id"] == target["class_id"]
            and _iou(cand["box"], target["box"]) >= min_iou
            and abs(cand["score"] - target["score"]) <= max_score_diff
        ]
        edges.sort(key=lambda idx: _iou(cand["box"], reference[idx]["box"]), reverse=True)
        adj.append(edges)

    match_ref = [-1] * len(reference)

    def _augment(native_idx, visited):
        for ref_idx in adj[native_idx]:
            if visited[ref_idx]:
                continue
            visited[ref_idx] = True
            if match_ref[ref_idx] == -1 or _augment(match_ref[ref_idx], visited):
                match_ref[ref_idx] = native_idx
                return True
        return False

    for native_idx in range(len(native)):
        _augment(native_idx, [False] * len(reference))

    return {native_idx: ref_idx for ref_idx, native_idx in enumerate(match_ref) if native_idx != -1}


def _contract_valid(detections):
    if len(detections) > TOP_K:
        return False
    for det in detections:
        score = det["score"]
        box = det["box"]
        if (
            not (SCORE_THRESHOLD < score <= 1.0)
            or not np.isfinite(score)
            or len(box) != 4
            or not np.isfinite(box).all()
            or box[0] > box[2]
            or box[1] > box[3]
            or det["class_id"] < 0
        ):
            return False
    return True


def _compare(native, reference, min_iou=MIN_IOU, max_score_diff=MAX_SCORE_DIFF):
    checks = [
        _check("native_contract", "Native score/top-K contract", int(_contract_valid(native)), "==", 1),
        _check(
            "reference_contract",
            "Reference score/top-K contract",
            int(_contract_valid(reference)),
            "==",
            1,
        ),
        _check("count", "Detection count", len(native), "==", len(reference)),
    ]
    matched = _bipartite_match(native, reference, min_iou=min_iou, max_score_diff=max_score_diff)
    checks.append(
        _check("matched", "One-to-one matched detections", len(matched), "==", len(reference))
    )
    for index, candidate in enumerate(native):
        ref_idx = matched.get(index)
        if ref_idx is None:
            same_class = [
                target for target in reference if target["class_id"] == candidate["class_id"]
            ]
            best_iou = max((_iou(candidate["box"], t["box"]) for t in same_class), default=0.0)
            best_score = min(
                (abs(candidate["score"] - t["score"]) for t in same_class), default=1.0
            )
            checks.extend(
                (
                    _check(f"label_{index}", "Same-class match", int(bool(same_class)), "==", 1),
                    _check(f"iou_{index}", "Box IoU", best_iou, ">=", min_iou),
                    _check(
                        f"score_{index}",
                        "Absolute score error",
                        best_score,
                        "<=",
                        max_score_diff,
                    ),
                )
            )
            continue
        target = reference[ref_idx]
        checks.extend(
            (
                _check(f"label_{index}", "Same-class match", 1, "==", 1),
                _check(
                    f"iou_{index}",
                    "Box IoU",
                    _iou(candidate["box"], target["box"]),
                    ">=",
                    min_iou,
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


def test_compare_bipartite_handles_ambiguous_permutation_and_rejects_mismatches():
    # Greedy highest-IoU would pair native[0] -> ref[0] (IoU ~0.98) leaving native[1]
    # unable to match ref[1], whereas exact one-to-one matching pairs (0->1, 1->0).
    ref = [
        {"class_id": 3, "score": 0.90, "box": [0.0, 0.0, 100.0, 100.0]},
        {"class_id": 3, "score": 0.90, "box": [2.0, 0.0, 102.0, 100.0]},
    ]
    native = [
        {"class_id": 3, "score": 0.90, "box": [0.5, 0.0, 100.5, 100.0]},
        {"class_id": 3, "score": 0.90, "box": [-1.5, 0.0, 98.5, 100.0]},
    ]
    assert all(c["passed"] for c in _compare(native, ref))

    wrong_class = [dict(native[0], class_id=1), native[1]]
    assert not all(c["passed"] for c in _compare(wrong_class, ref))

    wrong_score = [dict(native[0], score=0.70), native[1]]
    assert not all(c["passed"] for c in _compare(wrong_score, ref))

    # Detection just below SCORE_THRESHOLD (0.5) must fail contract even within MAX_SCORE_DIFF
    near_ref = [{"class_id": 3, "score": 0.51, "box": [0.0, 0.0, 100.0, 100.0]}]
    below_cutoff = [{"class_id": 3, "score": 0.49, "box": [0.0, 0.0, 100.0, 100.0]}]
    assert not all(c["passed"] for c in _compare(below_cutoff, near_ref))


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
        assert {labels[detection["class_id"]] for detection in reference} >= {"car"}
    with evidence_stage("comparison"):
        native_overlay = tmp_path / "native.png"
        reference_overlay = tmp_path / "reference.png"
        _overlay(image, native, labels, native_overlay)
        _overlay(image, reference, labels, reference_overlay)
        record_evidence(
            "native",
            {
                "image": native_overlay,
                "text": _summary(native, labels),
                "detections": native,
            },
        )
        record_evidence(
            "reference",
            {
                "image": reference_overlay,
                "text": _summary(reference, labels),
                "detections": reference,
            },
        )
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
                "label": f"LW-DETR Small 60e COCO ({case_name})",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_overlay,
                "reference": reference_overlay,
                "checks": checks,
            },
        )
        assert all(check["passed"] for check in checks), checks
