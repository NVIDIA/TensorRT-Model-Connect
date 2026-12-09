# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned conditioned point forecasts through native Task and CLI."""

import gc
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/informer-tourism-monthly.json").read_text()
)


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"informer", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Informer E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_INFORMER_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures():
    def features(start, length):
        index = np.arange(start, start + length, dtype=np.float32)
        return np.stack(
            [(index % 12) / np.float32(11) - np.float32(0.5), np.log10(index + np.float32(2))], -1
        ).tolist()

    t = np.arange(61, dtype=np.float32)
    values = (
        np.float32(100)
        + np.float32(10) * np.sin(t * np.float32(2 * np.pi / 12))
        + np.float32(1.3) * t
    ).astype(np.float32)
    first = dict(
        past_values=values.tolist(),
        past_time_features=features(0, 61),
        future_time_features=features(61, 24),
        static_categorical_features=[0],
    )
    missing = json.loads(json.dumps(first))
    missing["observed_mask"] = [0 if i % 7 == 0 else 1 for i in range(61)]
    missing["past_values"] = [
        v * m for v, m in zip(missing["past_values"], missing["observed_mask"])
    ]
    other = json.loads(json.dumps(first))
    other["static_categorical_features"] = [365]
    other["future_time_features"] = features(64, 24)
    return [first, missing, other, json.loads(json.dumps(first))]


def reference(root, requests, case):
    import torch
    from transformers import InformerForPrediction
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from families.informer.model import _open_torch_checkpoint

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, info = InformerForPrediction.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert (
        not info["missing_keys"]
        and not info["unexpected_keys"]
        and not info["mismatched_keys"]
        and not info["error_msgs"]
    )
    raw = _open_torch_checkpoint(root)
    state = model.state_dict()
    assert raw.keys() == state.keys()
    for name, value in raw.items():
        np.testing.assert_array_equal(value, state[name].detach().numpy())
    del raw, state
    model = model.cuda().eval()
    results = []
    assert case["forecast_policy"] == "autoregressive_conditional_mean"
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for request in requests:
            values = torch.tensor([request["past_values"]], device="cuda", dtype=torch.float32)
            mask = torch.tensor(
                [request.get("observed_mask", [1] * 61)], device="cuda", dtype=torch.float32
            )
            past = torch.tensor([request["past_time_features"]], device="cuda", dtype=torch.float32)
            future = torch.tensor(
                [request["future_time_features"]], device="cuda", dtype=torch.float32
            )
            category = torch.tensor(
                [request["static_categorical_features"]], device="cuda", dtype=torch.long
            )
            inputs, loc, scale, static = model.model.create_network_inputs(
                values, past, static_categorical_features=category, past_observed_mask=mask
            )
            torch.manual_seed(case["attention_seed"])
            memory = model.model.encoder(inputs_embeds=inputs).last_hidden_state
            history = (values - loc) / scale
            features = torch.cat([static[:, None].expand(-1, 24, -1), future], -1)
            forecast = []
            for step in range(1, 25):
                lags = model.model.get_lagged_subsequences(
                    history, subsequences_length=step, shift=1
                ).reshape(1, step, -1)
                decoder_inputs = torch.cat([lags, features[:, :step]], -1)
                decoded = model.model.decoder(
                    inputs_embeds=decoder_inputs, encoder_hidden_states=memory, use_cache=False
                )
                params = model.parameter_projection(decoded.last_hidden_state[:, -1:])
                mean = model.output_distribution(params, loc=loc, scale=scale).mean
                forecast.append(float(mean.item()))
                history = torch.cat([history, (mean - loc) / scale], 1)
            results.append(forecast)
    del (
        model,
        values,
        mask,
        past,
        future,
        category,
        inputs,
        loc,
        scale,
        static,
        memory,
        history,
        features,
        decoded,
        params,
        mean,
    )
    gc.collect()
    torch.cuda.empty_cache()
    return results


def _native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    binary = Path(os.environ.get("TRTMC_BINARY") or runtime / "trtmc").resolve()
    assert binary.is_file() and os.access(binary, os.X_OK), f"missing native executable: {binary}"
    consumer = native_build / "informer_e2e"
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        helper_build = ["cmake", "--build", str(native_build), "--target", "informer_e2e"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": helper_build})
            subprocess.run(helper_build, check=True, timeout=1800)
    assert consumer.is_file() and os.access(consumer, os.X_OK), f"missing native executable: {consumer}"
    return runtime, binary, consumer


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.informer.tests.math_check import check_stages

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32" and case["attention_seed"] == 0
    runtime, binary, consumer = _native_paths()
    check_stages()
    root = checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == "informer"
    requests = fixtures()
    benchmark_input = Path(__file__).parent / case["inputs"]["request_path"]
    assert json.loads(benchmark_input.read_text()) == requests[0]
    record_evidence("inputs", dict(manifest=MANIFEST, case=case, requests=requests))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, requests, case)
    assert expected[0] == expected[-1] and expected[0] != expected[2]
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert np.asarray(actual).shape == (4, 24)
    np.testing.assert_allclose(
        actual, expected, atol=case["forecast_atol"], rtol=case["forecast_rtol"]
    )
    assert actual[0] == actual[-1]
    with evidence_stage("cli"):
        path = tmp_path / "request.json"
        path.write_text(json.dumps(requests[0]))
        command = [
            str(binary),
            "forecast-conditioned",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--input",
            str(path),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["shape"] == [24]
        np.testing.assert_allclose(
            cli["values"], expected[0], atol=case["forecast_atol"], rtol=case["forecast_rtol"]
        )
        assert cli["values"] == actual[0]
        record_evidence("commands", dict(argv=command))
        # The legacy JSON input can express a fractional mask that the typed byte mask cannot.
        invalid = dict(requests[0], observed_mask=[0.5] + [1] * 60)
        path.write_text(json.dumps(invalid))
        rejection = subprocess.run(command, capture_output=True, text=True, timeout=300)
        assert rejection.returncode != 0 and not rejection.stdout.strip()
        assert "mask" in rejection.stderr.lower(), rejection.stderr
    record_evidence("native", actual)
