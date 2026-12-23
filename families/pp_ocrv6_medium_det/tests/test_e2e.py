# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate native text boxes through the CLI against the official PyTorch model."""

import json
import math
import os
import subprocess
from collections import deque
from pathlib import Path

import pytest

from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

TESTS = Path(__file__).resolve().parent
REPOSITORY = TESTS.parents[2]
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TESTS / "manifests").glob("*.json"))
]
FAMILY = MANIFESTS[0]["family"]
CASE_MANIFESTS = {
    case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]
}
CASES = list(CASE_MANIFESTS)
MANIFEST_NAMES = {manifest["name"] for manifest in MANIFESTS}


def _selection(cfg):
    models = {
        key.strip()
        for argument in cfg.getoption("--e2e-model") or []
        for key in argument.split(",")
        if key.strip()
    }
    if models_file := cfg.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = {
        key.strip()
        for argument in cfg.getoption("--e2e-testcase") or []
        for key in argument.split(",")
        if key.strip()
    }
    return models, cases


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selection(metafunc.config)
    selected = [
        name
        for name in CASES
        if (not models or models.intersection((name, FAMILY, CASE_MANIFESTS[name]["name"])))
        and (not cases or name in cases)
    ]
    if not selected and (models | cases).intersection({FAMILY, *MANIFEST_NAMES, *CASES}):
        raise pytest.UsageError(f"explicit E2E selection matches no {FAMILY} case: {sorted(cases)}")
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
            for name in selected
        ]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    ((repo_id, revision),) = {
        (manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS
    }
    location = snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True)
    return Path(location)


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    from tensorrt_model_connect import BuildRequest, build

    built = {}

    def bundle(manifest):
        if manifest["name"] not in built:
            target = tmp_path_factory.mktemp("detector-bundle") / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=target,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            assert target.is_file()
            built[manifest["name"]] = target
        return built[manifest["name"]]

    return bundle


@pytest.fixture
def bundle(case_name, bundles):
    return bundles(CASE_MANIFESTS[case_name])


def _draw_input(path, case):
    from PIL import Image, ImageDraw, ImageFont

    size, lines = {
        "landscape": ((896, 416), ("MODEL CONNECT", "Invoice 2048", "Total 125.00 USD")),
        "portrait": ((736, 928), ("FIELD NOTES", "North station", "CHECKPOINT 07")),
        "strip": ((1200, 64), ("NORTH", "EAST", "WEST")),
    }[case]
    page = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(page)
    font_size = 46 if case == "strip" else 55
    try:
        font = ImageFont.load_default(size=font_size)
    except TypeError:
        # Pillow 10.0 supplies an unscaled bitmap font.
        font = ImageFont.load_default()
    scale = 1 if isinstance(font, ImageFont.FreeTypeFont) else font_size // 11
    for index, text in enumerate(lines):
        point = (54 + index * 390, 6) if case == "strip" else (54, 52 + index * 104)
        if scale == 1:
            draw.text(point, text, font=font, fill=(10, 28, 57))
        else:
            left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
            stamp = Image.new("RGB", (right - left, bottom - top), "white")
            ImageDraw.Draw(stamp).text((-left, -top), text, font=font, fill=(10, 28, 57))
            page.paste(
                stamp.resize((stamp.width * scale, stamp.height * scale), Image.Resampling.NEAREST),
                point,
            )
    page.save(path)
    return size, lines


def _required_path(value, label):
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value).resolve()
    assert path.exists(), f"{label} does not exist: {path}"
    return path


def _run_json(binary, runtime_root, bundle_path, image):
    command = [
        str(binary),
        "detect",
        str(bundle_path),
        "--runtime-root",
        str(runtime_root),
        "--image",
        str(image),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        path for path in (str(runtime_root), env.get("LD_LIBRARY_PATH")) if path
    )
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    payloads = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, result.stdout
    return payloads[0]


def _reference(checkpoint_path, image, output):
    assert all(manifest["reference_environment"] == "isolated" for manifest in MANIFESTS), (
        "expected an isolated reference"
    )
    python = prepared_python(REPOSITORY, FAMILY, dict(os.environ))
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    command = [python, TESTS / "reference" / "run.py", checkpoint_path, image, output]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    return json.loads(output.read_text(encoding="utf-8"))


def _native_boxes(payload, size):
    assert (payload["image_width"], payload["image_height"]) == size
    assert payload["box_format"] == "xyxy"
    assert payload["coordinate_space"] == "original_image_pixels"
    boxes = list(zip(*[iter(payload["boxes"])] * 4, strict=True))
    return [
        {"box": list(box), "score": score, "label": label}
        for box, score, label in zip(boxes, payload["scores"], payload["classes"], strict=True)
    ]


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _iou(a, b):
    intersection = _area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    union = _area(a) + _area(b) - intersection
    return intersection / union if union else 0.0


def _check(name, actual, operator, expected, passed):
    return {
        "name": name,
        "label": name.replace("_", " "),
        "scope": "independent_reference",
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": passed,
    }


# Three FP32 GB300 cases produced nine exact boxes with score deltas below 3e-7.
# The regression tests include shifted boxes and a 0.02 confidence error.
MIN_IOU = 0.95
MAX_SCORE_ERROR = 0.015
# FP8 cases on B200 and B300: box IoU at least 0.957 and score error at most 0.027. Builds
# with the activation scales multiplied by 0.1 find no box, and by 0.3 give score errors
# of 0.044 to 0.11 and unmatched boxes, so both fail these bounds.
BOUNDS = {"none": (MIN_IOU, MAX_SCORE_ERROR), "fp8": (0.90, 0.04)}


def _match_boxes(native, reference, min_iou=MIN_IOU, max_score_error=MAX_SCORE_ERROR):
    candidates = [
        [
            j
            for j, expected in enumerate(reference)
            if actual["label"] == expected["label"]
            and abs(actual["score"] - expected["score"]) <= max_score_error
            and _iou(actual["box"], expected["box"]) >= min_iou
        ]
        for actual in native
    ]
    assigned, owners = {}, {}
    for index in range(len(native)):
        queue = deque([index])
        visited = {index}
        parent = {}
        free = None
        # Find an augmenting path, allowing earlier detections to change partners.
        while queue and free is None:
            current = queue.popleft()
            for candidate in candidates[current]:
                if candidate in parent:
                    continue
                parent[candidate] = current
                owner = owners.get(candidate)
                if owner is None:
                    free = candidate
                    break
                if owner not in visited:
                    visited.add(owner)
                    queue.append(owner)
        while free is not None:
            current = parent[free]
            old = assigned.get(current)
            assigned[current] = free
            owners[free] = current
            free = old
    return assigned


def _comparison(native, reference, quantization="none"):
    min_iou, max_score_error = BOUNDS[quantization]
    checks = [
        _check("detection_count", len(native), "==", len(reference), len(native) == len(reference)),
        _check("detected_text_regions", len(native), ">=", 3, len(native) >= 3),
    ]
    assignments = _match_boxes(native, reference, min_iou, max_score_error)
    unmatched_native = (i for i in range(len(native)) if i not in assignments)
    unmatched_reference = sorted(set(range(len(reference))) - set(assignments.values()))
    # Pair the remaining boxes only to show the failing metrics in the report.
    assignments.update(zip(unmatched_native, unmatched_reference))
    for index, reference_index in sorted(assignments.items()):
        detection = native[index]
        match = reference[reference_index]
        iou = _iou(detection["box"], match["box"])
        delta = abs(detection["score"] - match["score"])
        label = detection["label"]
        checks.extend(
            (
                _check(f"box_{index}_iou", iou, ">=", min_iou, iou >= min_iou),
                _check(
                    f"box_{index}_score_error",
                    delta,
                    "<=",
                    max_score_error,
                    delta <= max_score_error,
                ),
                _check(
                    f"box_{index}_class_id", label, "==", match["label"], label == match["label"]
                ),
            )
        )
    return checks


def _overlay(input_path, path, boxes):
    from PIL import Image, ImageDraw

    image = Image.open(input_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for detection in boxes:
        draw.rectangle(detection["box"], outline="#087b31", width=3)
    image.save(path)


def test_e2e(case_name, checkpoint, bundle, tmp_path):
    image = tmp_path / "input.png"
    size, lines = _draw_input(image, case_name.rsplit("-", 1)[1])
    record_evidence("inputs", {"image": image, "visible_text": list(lines)})
    manifest = CASE_MANIFESTS[case_name]
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
            "quantization": manifest.get("quantization", "none"),
        },
    )
    binary = _required_path(os.getenv("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.getenv("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    with evidence_stage("native"):
        native = _native_boxes(_run_json(binary, runtime_root, bundle, image), size)
    reference_json = tmp_path / "reference-boxes.json"
    with evidence_stage("reference"):
        reference = _reference(checkpoint, image, reference_json)

    for item in (*native, *reference):
        x1, y1, x2, y2 = item["box"]
        assert 0 <= x1 < x2 <= size[0] and 0 <= y1 < y2 <= size[1]
        assert item["label"] == 0 and math.isfinite(item["score"]) and 0.0 <= item["score"] <= 1.0
    checks = _comparison(native, reference, manifest.get("quantization", "none"))
    if evidence_enabled():
        native_json = tmp_path / "native-boxes.json"
        native_json.write_text(json.dumps(native, indent=2), encoding="utf-8")
        for role, boxes in (("native", native), ("reference", reference)):
            overlay = tmp_path / f"{role}-overlay.png"
            _overlay(image, overlay, boxes)
            record_evidence(role, {"image": overlay, "boxes": boxes})
        record_evidence(
            "reference_comparison",
            {
                "label": "Text-region boxes and confidence scores",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_json,
                "reference": reference_json,
                "checks": checks,
            },
        )
    assert all(check["passed"] for check in checks), checks


def test_explicit_testcase_matches_a_collected_case(request):
    models, requested = _selection(request.config)
    own_names = {FAMILY, *MANIFEST_NAMES, *CASES}
    if not requested or (models and not models.intersection(own_names)):
        return
    collected = {
        item.callspec.params["case_name"]
        for item in request.session.items
        if (getattr(item, "originalname", None) or "").endswith("e2e")
        and "case_name" in getattr(getattr(item, "callspec", None), "params", {})
    }
    assert requested <= collected, f"E2E cases were not collected: {sorted(requested - collected)}"
