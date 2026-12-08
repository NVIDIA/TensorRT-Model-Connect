# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from families.lightglue.config import HEIGHT, WIDTH, read_config
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "lightglue-superpoint.json").read_text(encoding="utf-8")
)
FAMILY = MANIFEST["family"]
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _selection(options):
    def split(values):
        return {item.strip() for value in values or () for item in value.split(",") if item.strip()}

    models = split(options.getoption("--e2e-model"))
    testcases = split(options.getoption("--e2e-testcase"))
    models_file = options.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return models, testcases


def pytest_generate_tests(metafunc):
    if "case_name" in metafunc.fixturenames:
        # Collect every case so testcase-only selection can identify its owning family.
        metafunc.parametrize("case_name", sorted(CASES))


def _require_selected(request, case_name):
    models, testcases = _selection(request.config)
    targets = {FAMILY, MANIFEST["name"], *CASES}
    if not (models or testcases) or (models and models.isdisjoint(targets)):
        pytest.skip("Select a LightGlue E2E case explicitly")

    selected = {
        name
        for name in CASES
        if (not models or {name, FAMILY, MANIFEST["name"]} & models)
        and (not testcases or name in testcases)
    }
    if not selected:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and "e2e" in (item.originalname or "")
        }
        if not models and not testcases.isdisjoint(collected):
            pytest.skip("The selected case belongs to another family")
        pytest.fail("The E2E selections match no LightGlue case")
    if case_name not in selected:
        pytest.skip("Another LightGlue case was selected")


def _images(directory, offset):
    from PIL import Image, ImageDraw

    canvas = Image.new("L", (WIDTH, HEIGHT), 32)
    draw = ImageDraw.Draw(canvas)
    rng = np.random.default_rng(384)
    for y in range(56, HEIGHT - 63, 48):
        for x in range(56, WIDTH - 63, 54):
            shape = rng.integers(0, 2, (5, 5))
            draw.rectangle((x - 3, y - 3, x + 27, y + 27), outline=220, width=2)
            for row, column in zip(*np.nonzero(shape), strict=True):
                left, top = x + column * 5, y + row * 5
                draw.rectangle((left, top, left + 4, top + 4), fill=245)
    shifted = Image.new("L", canvas.size, 32)
    shifted.paste(canvas, tuple(offset))
    files = directory / "first.png", directory / "second.png"
    canvas.convert("RGB").save(files[0])
    shifted.convert("RGB").save(files[1])
    return files


@cache
def _runner(native_dir):
    subprocess.run(
        [
            "cmake",
            "--build",
            str(native_dir),
            "--parallel",
            "2",
            "--target",
            "test_lightglue_runtime",
        ],
        check=True,
        timeout=600,
    )
    return native_dir / "test_lightglue_runtime"


def _reference(model_dir, files):
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from transformers import (
        LightGlueConfig,
        LightGlueForKeypointMatching,
        LightGlueImageProcessor,
        SuperPointConfig,
    )

    native_config = read_config(model_dir)
    # Construct the two built-in configs explicitly. No config-driven Auto loading.
    config = LightGlueConfig(
        keypoint_detector_config=SuperPointConfig(
            keypoint_threshold=native_config.keypoint_threshold
        ),
        depth_confidence=native_config.depth_confidence,
        width_confidence=native_config.width_confidence,
        filter_threshold=native_config.filter_threshold,
        attn_implementation="eager",
    )
    model = LightGlueForKeypointMatching(config)
    model.load_state_dict(load_file(model_dir / "model.safetensors"), strict=True)
    model.eval()
    processor = LightGlueImageProcessor()
    with Image.open(files[0]) as first, Image.open(files[1]) as second:
        inputs = processor([first.convert("RGB"), second.convert("RGB")], return_tensors="pt")
    # Use the CPU FP32 reference to avoid target-specific attention kernels or TF32.
    with torch.inference_mode():
        result = model(**inputs)
    keypoints = result.keypoints[0].cpu().numpy() * [WIDTH, HEIGHT]
    matches = result.matches[0, 0].cpu().numpy()
    scores = result.matching_scores[0, 0].cpu().numpy()
    mask = result.mask[0, 0].cpu().numpy().astype(bool)
    first = np.flatnonzero(mask & (matches >= 0))
    second = matches[first]
    counts = result.mask[0].sum(-1).cpu().numpy()
    assert np.all(second < counts[1])
    return counts, np.column_stack(
        (keypoints[0, first], keypoints[1, second], first, second, scores[first])
    )


def _overlay(files, rows, destination):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (2 * WIDTH, HEIGHT))
    for index, path in enumerate(files):
        with Image.open(path) as image:
            canvas.paste(image, (index * WIDTH, 0))
    draw = ImageDraw.Draw(canvas)
    if len(rows) > 80:
        rows = rows[np.linspace(0, len(rows) - 1, 80, dtype=int)]
    for x0, y0, x1, y1, *_ in rows:
        x1 += WIDTH
        draw.line((x0, y0, x1, y1), fill=(29, 161, 242), width=1)
        for x, y in ((x0, y0), (x1, y1)):
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(255, 216, 67))
    canvas.save(destination)


def _by_coordinate(matches):
    result = {tuple(np.rint(row[:4]).astype(int)): row[-1] for row in matches}
    assert len(result) == len(matches)
    return result


def _comparison(native, reference, offset):
    native_by_coord, reference_by_coord = _by_coordinate(native), _by_coordinate(reference)
    common = native_by_coord.keys() & reference_by_coord.keys()
    union = native_by_coord.keys() | reference_by_coord.keys()
    agreement = len(common) / max(1, len(union))
    error = max(
        (abs(native_by_coord[key] - reference_by_coord[key]) for key in common), default=1.0
    )
    if len(native):
        displacement = native[:, 2:4] - native[:, :2]
        geometry_error = float(np.median(np.linalg.norm(displacement - offset, axis=1)))
    else:
        geometry_error = float(np.hypot(WIDTH, HEIGHT))
    return [
        _check("coordinate_iou", "Matched coordinate pair IoU", agreement, ">=", 0.90),
        _check("score_max_error", "Maximum score error on shared pairs", error, "<=", 0.02),
        _check("matching_count", "Independent shared matches", len(common), ">=", 20),
        _check(
            "geometry_error",
            "Median error from the known translation",
            geometry_error,
            "<=",
            2.0,
            scope="contract",
        ),
    ]


def _check(name, label, actual, operator, expected, *, scope="independent_reference"):
    passed = actual >= expected if operator == ">=" else actual <= expected
    return {
        "name": name,
        "label": label,
        "scope": scope,
        "actual": float(actual),
        "operator": operator,
        "expected": expected,
        "passed": bool(passed),
    }


@pytest.fixture(scope="module")
def lightglue_bundle(tmp_path_factory):
    from huggingface_hub import snapshot_download

    model_dir = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    bundle = tmp_path_factory.mktemp(FAMILY) / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir,
            bundle,
            FAMILY,
            MANIFEST["task"],
            MANIFEST["precision"],
            backend=MANIFEST["backend"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    return model_dir, bundle


@pytest.mark.gpu
@pytest.mark.trt
def test_lightglue_e2e(request, case_name, tmp_path):
    _require_selected(request, case_name)
    model_dir, bundle = request.getfixturevalue("lightglue_bundle")
    native_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    runtime_dir = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    offset = CASES[case_name]["offset"]
    files = _images(tmp_path, offset)
    record_evidence("inputs", {"first_image": files[0], "second_image": files[1]})
    native_file = tmp_path / "native.json"
    subprocess.run(
        [_runner(native_dir), bundle, runtime_dir, *files, native_file], check=True, timeout=240
    )
    result = json.loads(native_file.read_text(encoding="utf-8"))
    native = np.asarray(result["matches"], dtype=np.float64).reshape(-1, 7)
    native_counts = [result["first_count"], result["second_count"]]
    assert np.isfinite(native).all()
    assert np.all((native[:, 4:6] >= 0) & (native[:, 4:6] < native_counts))
    reference_counts, reference = _reference(model_dir, files)
    assert np.isfinite(reference).all()
    checks = _comparison(native, reference, offset)
    paths = {}
    views = [
        {"title": "Input / First image", "image": files[0]},
        {"title": "Input / Second image", "image": files[1]},
    ]
    for role, rows, counts in (
        ("native", native, native_counts),
        ("reference", reference, reference_counts),
    ):
        overlay = tmp_path / f"{role}.png"
        _overlay(files, rows, overlay)
        path = tmp_path / f"{role}.npz"
        np.savez_compressed(path, matches=rows, keypoint_counts=counts)
        record_evidence(role, {"image": overlay, "match_count": len(rows), "values": path})
        views.append({"title": f"Sample 1 / {role.title()}", "image": overlay})
        paths[role] = path
    record_evidence("views", views)
    record_evidence(
        "reference_comparison",
        {
            "label": "Hugging Face Transformers FP32",
            "scope": "independent_reference",
            "enforced": True,
            **paths,
            "checks": checks,
        },
    )
    for check in checks:
        assert check["passed"], check
