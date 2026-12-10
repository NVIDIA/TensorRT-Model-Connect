# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check native structure and greedy tokens against the independent checkpoint."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifests/slanext-wired-fp32.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _selection_decision(models, testcases, name, collected, enabled):
    identities = {MANIFEST["family"], MANIFEST["name"], MANIFEST["hf_id"]}
    model_cases = CASES.keys() if models & identities else models & CASES.keys()
    if model_cases and testcases - CASES.keys():
        raise ValueError(
            f"Requested SLANeXt testcases are unknown: {sorted(testcases - CASES.keys())}"
        )
    if model_cases and testcases and not model_cases & testcases:
        raise ValueError(f"SLANeXt model selection excludes testcases: {sorted(testcases)}")
    if testcases - collected:
        raise ValueError(f"Uncollected E2E testcases: {sorted(testcases - collected)}")
    return bool(
        (not models or models & (identities | {name}))
        and (not testcases or name in testcases)
        and (models or testcases or enabled)
    )


def _names(values):
    return {value.strip() for entries in values for value in entries.split(",") if value.strip()}


def _selected(request, name):
    config = request.config
    models = list(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.extend(
            line
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcases = _names(config.getoption("--e2e-testcase", default=[]) or [])
    collected = set()
    for item in request.session.items:
        params = getattr(item, "callspec", None)
        if params is not None and item.get_closest_marker("e2e") is not None:
            collected.add(params.id)
            collected.update(value for value in params.params.values() if isinstance(value, str))
    return _selection_decision(
        _names(models), testcases, name, collected, os.environ.get("TRTMC_E2E") == "1"
    )


def _required_path(variable, *, directory=False):
    value = os.environ.get(variable)
    assert value, f"Selected E2E requires {variable}"
    path = Path(value).resolve()
    assert path.is_dir() if directory else path.is_file(), path
    return path


def _run_json(args, output):
    error_log = output.with_suffix(".stderr.log")
    try:
        with output.open("w") as stdout, error_log.open("w") as stderr:
            subprocess.run(
                [str(arg) for arg in args], check=True, stdout=stdout, stderr=stderr, timeout=120
            )
    finally:
        record_evidence(output.stem + "_logs", {"stdout": output, "stderr": error_log})
    return json.loads(output.read_text())


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    destination = tmp_path_factory.mktemp("slanext") / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=destination,
            family=MANIFEST["family"],
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    return destination


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp32")
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_slanext_wired_e2e(case_name, tmp_path, request):
    if not _selected(request, case_name):
        pytest.skip("This SLANeXt case was not selected")
    case = CASES[case_name]
    image = ROOT / case["test_image"]
    assert image.is_file()
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT", directory=True)
    record_evidence("inputs", {"image": image, "prompt": case["prompt"]})
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}
    )
    with evidence_stage("official_transformers"):
        reference_path = ROOT / "references" / f"{image.stem}.json"
        oracle = json.loads(reference_path.read_text())
        assert oracle["input_file"] == case["test_image"]
        assert oracle["hf_id"] == MANIFEST["hf_id"]
        assert oracle["hf_revision"] == MANIFEST["hf_revision"]
        assert oracle["precision"] == MANIFEST["precision"]
        record_evidence("reference", oracle)
        assert oracle["transformers_version"] == "5.16.1"

    with evidence_stage("public_bundle_build"):
        native_bundle = request.getfixturevalue("bundle")

    with evidence_stage("native_cli"):
        native_path = tmp_path / "native.json"
        actual = _run_json(
            [
                binary,
                "run",
                native_bundle,
                "--runtime-root",
                runtime,
                "--image",
                image,
                "--prompt",
                case["prompt"],
            ],
            native_path,
        )
    record_evidence("native", actual)
    actual_text, reference_text = actual["text"], oracle["text"]
    actual_ids, reference_ids = actual["token_ids"], oracle["token_ids"]
    row_count = actual_text.count("<tr>")
    cell_count = actual_text.count("</td>")
    checks = [
        ("Exact HTML structure", "independent_reference", int(actual_text == reference_text), 1),
        ("Exact greedy token IDs", "independent_reference", int(actual_ids == reference_ids), 1),
        ("Visible table rows", "contract", row_count, case["table_rows"]),
        ("Visible table cells", "contract", cell_count, case["table_cells"]),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Native HTML and greedy token IDs match the Transformers reference",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": label,
                    "label": label,
                    "scope": scope,
                    "actual": value,
                    "operator": "==",
                    "expected": expected,
                    "passed": value == expected,
                }
                for label, scope, value, expected in checks
            ],
        },
    )
    assert actual_text == reference_text
    assert actual_ids == reference_ids
    assert row_count == case["table_rows"]
    assert cell_count == case["table_cells"]
