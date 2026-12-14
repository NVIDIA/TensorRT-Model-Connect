# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check recognition through the native public task against the official model."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.ci.environment import prepared_python
from tools.e2e_evidence import evidence_stage, record_evidence

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parents[2]
MANIFEST = json.loads((TESTS / "manifests/pp-ocrv6-tiny-rec.json").read_text(encoding="utf-8"))
FAMILY = MANIFEST["family"]
CASES = {
    "pp-ocrv6-tiny-rec-padded": ("HELLO2026", 360, 72, 48),
    "pp-ocrv6-tiny-rec-wide": ("TENSOR CONNECT 2048", 750, 72, 52),
}


def _selection(config):
    def selection(option):
        return {
            token.strip()
            for value in config.getoption(option) or []
            for token in value.split(",")
            if token.strip()
        }

    selectors = selection("--e2e-model")
    if selector_file := config.getoption("--e2e-models-file"):
        selectors.update(
            value.strip()
            for value in Path(selector_file).read_text(encoding="utf-8").splitlines()
            if value.strip() and not value.lstrip().startswith("#")
        )
    return selectors, selection("--e2e-testcase")


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    selectors, cases = _selection(metafunc.config)
    names = [
        case
        for case in CASES
        if (not selectors or selectors.intersection((FAMILY, MANIFEST["name"], case)))
        and (not cases or case in cases)
    ]
    if not names and selectors.intersection({FAMILY, MANIFEST["name"], *CASES}):
        raise pytest.UsageError(f"no {FAMILY} E2E cases match {sorted(cases)}")
    if not selectors and not cases:
        names = [
            pytest.param(case, marks=pytest.mark.skip(reason="explicit E2E selection required"))
            for case in names
        ]
    metafunc.parametrize("case_name", names)


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    from tensorrt_model_connect import BuildRequest, build

    path = tmp_path_factory.mktemp("recognizer-bundle") / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=path,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    assert path.is_file()
    return path


def _required_path(variable):
    value = os.environ.get(variable)
    assert value, f"selected {FAMILY} E2E requires {variable}"
    path = Path(value).resolve()
    assert path.exists(), f"{variable} does not exist: {path}"
    return path


def _draw_input(case, path):
    from PIL import Image, ImageDraw, ImageFont

    text, width, height, size = CASES[case]
    image = Image.new("RGB", (width, height), "#fff8eb")
    font = ImageFont.load_default(size)
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    assert right - left < width and bottom - top < height
    draw.text(((width - left - right) / 2, (height - top - bottom) / 2), text, "#182844", font=font)
    image.save(path)
    return text


def _run_json(bundle_path, image):
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime), env.get("LD_LIBRARY_PATH")) if value
    )
    result = subprocess.run(
        [
            binary,
            "run",
            bundle_path,
            "--runtime-root",
            runtime,
            "--image",
            image,
            "--prompt",
            "",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    payloads = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, result.stdout
    return payloads[0]


def _reference(checkpoint, image, path):
    assert MANIFEST["reference_environment"] == "isolated"
    python = prepared_python(REPO, FAMILY, dict(os.environ))
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [python, TESTS / "reference/run.py", checkpoint, image, path],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(path.read_text(encoding="utf-8"))


def test_e2e(case_name, checkpoint, bundle, tmp_path):
    image = tmp_path / "input.png"
    visible_text = _draw_input(case_name, image)
    record_evidence("inputs", {"image": image, "visible_text": visible_text})
    with evidence_stage("native"):
        native = _run_json(bundle, image)
    with evidence_stage("reference"):
        reference = _reference(checkpoint, image, tmp_path / "reference.json")
    native_ids, native_text = native["token_ids"], native["text"]
    reference_ids, reference_text = reference["token_ids"], reference["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    assert reference_text == visible_text
    assert native_ids == reference_ids
    assert native_text == reference_text


def test_case_manifest_matches_e2e_cases():
    assert {test["name"] for test in MANIFEST["testcases"] if test["premerge"]} == CASES.keys()


def test_explicit_testcase_matches_a_collected_case(request):
    models, requested = _selection(request.config)
    if not requested or (models and not models.intersection({FAMILY, MANIFEST["name"], *CASES})):
        return
    collected = {
        item.callspec.params["case_name"]
        for item in request.session.items
        if (getattr(item, "originalname", None) or "").endswith("e2e")
        and "case_name" in getattr(getattr(item, "callspec", None), "params", {})
    }
    assert requested <= collected, f"E2E cases were not collected: {sorted(requested - collected)}"
