# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned Autoformer bundle and verify the public forecast Task."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from families.autoformer.tests.reference import forecast
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
FAMILY = "autoformer"
ELSEWHERE = "selected-elsewhere"
MANIFEST = json.loads(
    (ROOT / "manifests/autoformer-tourism-monthly.json").read_text(encoding="utf-8")
)
CASES = {case["name"]: case["inputs"] for case in MANIFEST["testcases"]}


def _names(raw):
    return {name.strip() for value in raw for name in value.split(",") if name.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    model_filters = _names(config.getoption("--e2e-model") or [])
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        lines = Path(models_file).read_text(encoding="utf-8").splitlines()
        model_filters |= _names([line for line in lines if not line.lstrip().startswith("#")])
    case_filters = _names(config.getoption("--e2e-testcase") or [])
    selected = [
        name
        for name in CASES
        if (not model_filters or model_filters.intersection({FAMILY, MANIFEST["name"], name}))
        and (not case_filters or name in case_filters)
    ]
    if model_filters.intersection({FAMILY, MANIFEST["name"], *CASES}) and not selected:
        raise pytest.UsageError("Autoformer E2E selector matches no case")
    if not model_filters and not case_filters:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="Explicit E2E selector required"))
            for name in selected
        ]
    if not model_filters and case_filters and not selected:
        selected = [ELSEWHERE]
    metafunc.parametrize("case_name", selected)


def _check_case_selection(case_name, request):
    config = request.config
    if config.getoption("--e2e-model") or config.getoption("--e2e-models-file"):
        return
    filters = _names(config.getoption("--e2e-testcase") or [])
    if not filters:
        return
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if hasattr(item, "callspec")
        and "case_name" in item.callspec.params
        and item.callspec.params["case_name"] != ELSEWHERE
        and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
    }
    unmatched = filters - collected
    if unmatched:
        pytest.fail(f"E2E selectors matched no collected cases: {sorted(unmatched)}")
    if case_name == ELSEWHERE:
        pytest.skip("The selection belongs to another collected family")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    from huggingface_hub import snapshot_download
    from transformers import AutoformerForPrediction

    directory = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    bundle = tmp_path_factory.mktemp("autoformer") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    reference = AutoformerForPrediction.from_pretrained(directory, local_files_only=True).eval()
    return bundle, reference


@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name, request, tmp_path):
    _check_case_selection(case_name, request)
    bundle, model = request.getfixturevalue("artifacts")
    inputs = CASES[case_name]
    history = tmp_path / "history.f32"
    mask = tmp_path / "observed.f32"
    np.asarray(inputs["past_values"], dtype=np.float32).tofile(history)
    np.asarray(inputs["observed_mask"], dtype=np.float32).tofile(mask)
    controls = {name: inputs[name] for name in ("series_id", "last_month", "series_age")}
    arguments = [
        os.environ["TRTMC_BINARY"],
        "forecast",
        str(bundle),
        "--runtime-root",
        os.environ["TRTMC_RUNTIME_ROOT"],
        "--input",
        str(history),
        "--mask",
        str(mask),
    ]
    for name, value in controls.items():
        arguments.extend(("--set", f"{name}={value}"))
    with evidence_stage("native"):
        process = subprocess.run(
            arguments, capture_output=True, text=True, timeout=120, check=False
        )
        assert process.returncode == 0, process.stderr
        result = json.loads(process.stdout)
    assert result["task"] == MANIFEST["task"]
    assert result["kind"] == "point"
    assert result["shape"] == [24, 1]
    assert result["horizon_steps"] == list(range(1, 25))
    native = np.asarray(result["values"], dtype=np.float32).reshape(24, 1)
    sdk_root = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    cli_values = tmp_path / "forecast.f32"
    native.tofile(cli_values)
    with evidence_stage("sdk"):
        for language in ("c", "cpp"):
            sdk = subprocess.run(
                [
                    str(sdk_root / f"test_autoformer_sdk_{language}"),
                    str(bundle),
                    os.environ["TRTMC_RUNTIME_ROOT"],
                    str(history),
                    str(mask),
                    str(cli_values),
                    *(str(controls[name]) for name in ("series_id", "last_month", "series_age")),
                ],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            assert sdk.returncode == 0, f"{language} SDK failed: {sdk.stderr}"
    values = np.fromfile(history, dtype=np.float32)
    observed = np.fromfile(mask, dtype=np.float32)
    with evidence_stage("reference"):
        reference = forecast(model, values, observed, **controls)
    assert np.isfinite(native).all() and np.isfinite(reference).all()

    record_evidence(
        "inputs",
        {
            "history_file": history,
            "observed_file": mask,
            "input_values": values,
            "observed_mask": observed,
            **controls,
        },
    )
    native_path, reference_path = tmp_path / "native.npy", tmp_path / "reference.npy"
    np.save(native_path, native)
    np.save(reference_path, reference)
    record_evidence("native", {"values": native, "file": native_path})
    record_evidence("reference", {"values": reference, "file": reference_path})
    thresholds = json.loads((ROOT / f"thresholds/{case_name}.json").read_text(encoding="utf-8"))[
        "threshold_overrides"
    ]
    error = native.astype(np.float64) - reference
    metrics = {
        "relative_l2_max": float(
            np.linalg.norm(error) / np.linalg.norm(reference.astype(np.float64))
        ),
        "max_absolute_error": float(np.max(np.abs(error))),
    }
    checks = [
        {
            "name": name,
            "label": name.replace("_", " "),
            "scope": "independent_reference",
            "actual": actual,
            "operator": "<=",
            "expected": thresholds[name],
            "passed": actual <= thresholds[name],
        }
        for name, actual in metrics.items()
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Student-t mean from the original history",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    # Two independent B300 / TensorRT 11.4 builds across both cases gave at
    # most 1.70e-7 relative L2 and 0.00031 absolute error. Shifting the month,
    # changing the category or ignoring the mask gave at least 0.016 relative
    # L2 and 63.0 absolute error across five Transformers negative controls.
    assert all(check["passed"] for check in checks), checks
