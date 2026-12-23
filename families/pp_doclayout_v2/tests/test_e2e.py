# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare both native Tasks against the official PP-DocLayoutV2 implementation."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from families.pp_doclayout_v2.tests.documents import make_document
from families.pp_doclayout_v2.tests.validation import compare_regions
from tensorrt_model_connect import BuildRequest, build
from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[2]
FAMILY = "pp_doclayout_v2"
MANIFESTS = tuple(
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TESTS / "manifests").glob("*.json"))
)
CASES = {case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]}


def _tokens(raw):
    return {item.strip() for value in raw or () for item in value.split(",") if item.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    cfg = metafunc.config
    models = _tokens(cfg.getoption("--e2e-model"))
    if path := cfg.getoption("--e2e-models-file"):
        models |= {
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    cases = _tokens(cfg.getoption("--e2e-testcase"))
    owned = {FAMILY, *CASES, *(manifest["name"] for manifest in MANIFESTS)}
    selected = [
        name
        for name, manifest in CASES.items()
        if (not models or models.intersection((name, FAMILY, manifest["name"])))
        and (not cases or name in cases)
    ]
    if not selected and (models | cases).intersection(owned):
        raise pytest.UsageError(f"explicit E2E selection matches no {FAMILY} case")
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
            for name in selected
        ]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    hubs = {(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}
    ((identifier, revision),) = hubs
    return Path(snapshot_download(repo_id=identifier, revision=revision, local_files_only=True))


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    base = tmp_path_factory.mktemp(FAMILY)
    paths = {}

    def obtain(manifest):
        name = manifest["name"]
        if name not in paths:
            target = base / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=target,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            assert target.is_file()
            paths[name] = target
        return paths[name]

    return obtain


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"selected {FAMILY} E2E requires {name}"
    path = Path(value).resolve()
    assert path.exists(), f"{name} does not exist: {path}"
    return path


def _native(command, bundle, image):
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        item for item in (str(runtime), env.get("LD_LIBRARY_PATH")) if item
    )
    completed = subprocess.run(
        [binary, command, bundle, "--runtime-root", runtime, "--image", image],
        env=env,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payloads = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
    (payload,) = payloads
    return payload


def _reference(checkpoint, image, output):
    python = prepared_python(REPO, FAMILY, os.environ)
    env = {
        key: value for key, value in os.environ.items() if key not in {"PYTHONHOME", "PYTHONPATH"}
    }
    completed = subprocess.run(
        [python, TESTS / "reference/run.py", checkpoint, image, output],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(output.read_text(encoding="utf-8"))


def _boxes(payload, ordered):
    if ordered:
        assert all(region["polygon"] == [] for region in payload["regions"])
        return [
            {"box": r["box"], "score": r["score"], "label": r["class_id"]}
            for r in payload["regions"]
        ]
    assert payload["box_format"] == "xyxy"
    assert payload["coordinate_space"] == "original_image_pixels"
    scores = payload["scores"]
    assert scores == sorted(scores, reverse=True)
    values = iter(payload["boxes"])
    boxes = zip(values, values, values, values, strict=True)
    return [
        {"box": box, "score": score, "label": label}
        for box, score, label in zip(boxes, scores, payload["classes"], strict=True)
    ]


def _overlay(image, regions, target, ordered):
    from PIL import Image, ImageDraw

    with Image.open(image) as inp:
        canvas = inp.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for rank, entry in enumerate(regions, 1):
        box = entry["box"]
        draw.rectangle(box, outline="#076d45", width=3)
        label = (
            f"{rank}. {entry['label']}" if ordered else f"{entry['label']} ({entry['score']:.2f})"
        )
        draw.text((box[0] + 3, max(0, box[1] - 14)), label, fill="#076d45")
    canvas.save(target)


@pytest.mark.e2e
def test_e2e(case_name, checkpoint, bundles, tmp_path):
    from PIL import Image

    manifest = CASES[case_name]
    assert manifest["reference_environment"] == "isolated"
    ordered = manifest["task"] == "document_layout"
    image = tmp_path / "document.png"
    with evidence_stage("preparation"):
        make_document(image, two_columns=case_name.endswith("two-column"))
    record_evidence("inputs", {"document": image, "task": manifest["task"]})
    record_evidence(
        "checkpoint",
        {
            "repo_id": manifest["hf_id"],
            "revision": manifest["hf_revision"],
            "precision": manifest["precision"],
        },
    )
    with evidence_stage("build"):
        bundle = bundles(manifest)
    record_evidence("bundle", {"path": str(bundle)})
    with evidence_stage("native"):
        payload = _native("layout" if ordered else "detect", bundle, image)
        with Image.open(image) as opened:
            assert (payload["image_width"], payload["image_height"]) == opened.size
        native = _boxes(payload, ordered)
    with evidence_stage("reference"):
        reference = _reference(checkpoint, image, tmp_path / "reference.json")
    with evidence_stage("compare"):
        checks = compare_regions(native, reference, ordered=ordered)
        if evidence_enabled():
            native_path = tmp_path / "native-overlay.png"
            reference_path = tmp_path / "reference-overlay.png"
            _overlay(image, native, native_path, ordered)
            _overlay(image, reference, reference_path, ordered)
            record_evidence("native", {"overlay": native_path, "regions": native})
            record_evidence("reference", {"overlay": reference_path, "regions": reference})
            record_evidence(
                "reference_comparison",
                {
                    "label": manifest["task"],
                    "scope": "independent_reference",
                    "enforced": True,
                    "native": native_path,
                    "reference": reference_path,
                    "checks": checks,
                },
            )
        assert all(check["passed"] for check in checks), checks
