# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned TimesFM 2.5 checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
MANIFEST = MANIFESTS[0]


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_filters = set()
    for value in metafunc.config.getoption("--e2e-model"):
        model_filters.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(Path(models_file).read_text().splitlines())
    case_filters = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        case_filters.update(value.split(","))
    enabled = bool(model_filters or case_filters)
    parameters = []
    for manifest, case in [(manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]]:
        if model_filters and not model_filters.intersection({"timesfm2_5", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select TimesFM 2.5 E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_TIMESFM2_5_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _series():
    import numpy as np

    x = np.arange(128, dtype=np.float32)
    values = [np.sin(x * np.float32(0.13)) + x * np.float32(0.01),
              3 + 2 * np.cos(np.arange(73, dtype=np.float32) * np.float32(0.2)),
              np.zeros(128, np.float32), np.full(128, 7, np.float32),
              np.linspace(-3, 1, 17, dtype=np.float32),
              np.sin(np.arange(193, dtype=np.float32) * np.float32(0.1))]
    return [*values, values[0]]


def _reference(model_dir, series, capacity):
    import torch
    from transformers import TimesFm2_5ModelForPrediction

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = TimesFm2_5ModelForPrediction.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
    expected = []
    for values in series:
        with torch.inference_mode():
            output = model(past_values=[torch.from_numpy(values).cuda()], forecast_context_len=capacity)
        expected.append({"values": output.mean_predictions[0].float().cpu().tolist(),
                         "shape": [model.config.horizon_length]})
    return expected


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = next((manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]
                          if case["name"] == case_name)
    import numpy as np
    from families.timesfm2_5.tests.math_check import check_forecast_graph

    assert case["reference_precision"] == "fp32"
    check_forecast_graph()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "timesfm2_5"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "timesfm2_5_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "timesfm2_5_e2e"
    assert consumer.is_file()
    series = _series()
    record_evidence("inputs", {"manifest": manifest, "case": case,
                              "series": [values.tolist() for values in series]})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"],
                                    "hf_revision": manifest["hf_revision"]})
    with evidence_stage("reference"):
        expected = _reference(model_dir, series, manifest["max_sequence_length"])
    assert expected[0]["values"] != expected[1]["values"]
    np.testing.assert_allclose(expected[2]["values"], 0, atol=1e-6, rtol=0)
    np.testing.assert_allclose(expected[3]["values"], 7, atol=1e-6, rtol=0)
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"values": values.tolist(), "explicit_observed": i == 1}
                                   for i, values in enumerate(series)]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        # FP32 bundles bound the absolute error; fp16 and FP8 bundles bound the error of each
        # series relative to max(1, its largest reference value).
        relative = "max_relative_error" in case
        error = 0.0
        for native, reference in zip(actual, expected):
            assert native["shape"] == reference["shape"]
            assert len(native["values"]) == reference["shape"][0]
            delta = float(np.max(np.abs(np.subtract(native["values"], reference["values"]))))
            if relative:
                delta /= max(1.0, float(np.max(np.abs(reference["values"]))))
            error = max(error, delta)
        bound = case["max_relative_error"] if relative else case["max_abs_error"]
        print(f"TimesFM 2.5 forecast parity: {'relative' if relative else 'absolute'} error {error:.4g} (bound {bound})")
        assert error <= bound
        assert actual[0] == actual[-1]
