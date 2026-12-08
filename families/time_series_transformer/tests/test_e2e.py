# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build

from families.time_series_transformer.tests.reference import forecast
from families.time_series_transformer.tests.selection import model_filters, selected_names
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/time-series-transformer-tourism-monthly.json").read_text(
        encoding="utf-8"
    )
)


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = model_filters(metafunc.config)
    tests = selected_names(metafunc.config, "--e2e-testcase")
    names = {case["name"] for case in MANIFEST["testcases"]}
    family_names = {MANIFEST["family"], MANIFEST["name"]}
    selected = [
        name
        for name in sorted(names)
        if (not models or models.intersection(family_names | {name}))
        and (not tests or name in tests)
    ]
    if not selected and models.intersection(family_names | names):
        raise pytest.UsageError("no Time Series Transformer E2E case matches both selectors")
    marks = [] if models or tests else [pytest.mark.skip(reason="select forecast E2E explicitly")]
    parameters = [pytest.param(name, id=name, marks=marks) for name in selected]
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if local := os.environ.get("TRTMC_TIME_SERIES_TRANSFORMER_MODEL_DIR"):
        return Path(local)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def request_data(masked):
    def time_features(start, length):
        t = np.arange(start, start + length)
        return np.column_stack([(t % 12) / 11 - 0.5, np.log10(t + 2)]).tolist()

    t = np.arange(61)
    # Synthetic monthly traffic with a trend and seasonal peaks. Missing values retain calendar time.
    values = 130 + 18 * np.cos((t - 6) * (2 * np.pi / 12)) + 1.4 * t
    masked_inputs = {}
    if masked:
        values *= 1024
        observed = t % 7 != 2
        values[~observed] = 0
        masked_inputs["observed_mask"] = observed.astype(int).tolist()
    return {
        "past_values": values.tolist(),
        "past_time_features": time_features(0, 61),
        "future_time_features": time_features(61, 24),
        "static_categorical_features": [365 if masked else 12],
        "static_real_features": [0.75 if masked else 0.25],
        **masked_inputs,
    }


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name, tmp_path, monkeypatch):
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))
    root = checkpoint()
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    # The reference is small; avoid starting a CPU thread pool for each test process.
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    request_path = tmp_path / f"{case_name}.json"
    request_path.write_text(
        json.dumps(request_data(case_name.endswith("-masked")), allow_nan=False), encoding="utf-8"
    )
    forecast_request = json.loads(request_path.read_text(encoding="utf-8"))
    record_evidence(
        "inputs",
        {
            "name": request_path.name,
            "input_values": np.asarray(forecast_request["past_values"], dtype=np.float32),
            "input_mask": forecast_request.get("observed_mask"),
            "request_file": request_path,
        },
    )
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}
    )
    with evidence_stage("reference"):
        expected = forecast(root, forecast_request, trust_remote_code=MANIFEST["trust_remote_code"])
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    command = [
        str(binary),
        "forecast-conditioned",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--input",
        str(request_path),
    ]
    with evidence_stage("native"):
        record_evidence("commands", {"argv": command})
        run = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
        assert run.returncode == 0, run.stderr
        native = json.loads(run.stdout)
    assert native["shape"] == [24]
    actual = np.asarray(native["values"], dtype=np.float32)
    assert actual.shape == expected.shape == (24,)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    metric = float(
        np.max(np.abs(actual.astype(np.float64) - expected))
        / max(1.0, float(np.max(np.abs(expected))))
    )
    # Two offline builds on Blackwell SM 10.3 (CUDA 13.4, TensorRT 11.4) measured
    # <2.0e-7 over all 24 steps per case. Zeroing decoder positions gave 0.117
    # (masked) and 0.198 (seasonal), above the 1e-4 limit.
    threshold = case["max_scaled_absolute_error"]
    native_file = tmp_path / "native.npy"
    reference_file = tmp_path / "reference.npy"
    np.save(native_file, actual)
    np.save(reference_file, expected)
    record_evidence("native", {"values": actual, "shape": [24]})
    record_evidence("reference", {"values": expected, "shape": [24]})
    record_evidence(
        "reference_comparison",
        {
            "label": "24-step autoregressive forecast",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": "max_scaled_absolute_error",
                    "label": "Maximum step error / forecast peak",
                    "scope": "independent_reference",
                    "actual": metric,
                    "operator": "<=",
                    "expected": threshold,
                    "passed": metric <= threshold,
                }
            ],
        },
    )
    assert metric <= threshold
