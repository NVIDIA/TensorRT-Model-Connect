# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned X-MOD checkpoint -> TensorRT bundle -> native Task -> English-adapter CLS features."""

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
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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
    for manifest, case in CASES.values():
        if model_filters and not model_filters.intersection({"xmod", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select X-MOD E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    path = os.environ.get("TRTMC_XMOD_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


def _reference(manifest, model_dir, texts, capacity):
    import torch
    from transformers import AutoTokenizer, XmodModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = XmodModel.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
        add_pooling_layer=False,
    ).cuda().eval()
    model.set_default_language(manifest["adapter_language"])
    results = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", padding="max_length", max_length=capacity).to("cuda")
        with torch.inference_mode():
            output = model(**inputs).last_hidden_state[0, 0].float().cpu().tolist()
        results.append({"source_ids": tokenizer.encode(text), "data": output, "dim": model.config.hidden_size})
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    import numpy as np
    from transformers import AutoTokenizer
    from families.xmod.tests.encoder_check import check_encoder

    assert case["reference_precision"] == "fp32"
    assert manifest["adapter_language"] == "en_XX"
    check_encoder(manifest["precision"])
    model_dir = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(model_dir))[0] == "xmod"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "xmod_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "xmod_e2e"
    assert consumer.is_file()
    capacity = manifest["max_sequence_length"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    boundary = " ".join(["test"] * (capacity - 2))
    overflow = boundary + " test"
    assert len(tokenizer.encode(boundary)) == capacity
    assert len(tokenizer.encode(overflow)) == capacity + 1
    texts = [*case["texts"], "▁hello", boundary, case["texts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"],
                                    "hf_revision": manifest["hf_revision"]})
    with evidence_stage("reference"):
        expected = _reference(manifest, model_dir, texts, manifest["max_sequence_length"])
    assert expected[0]["data"] != expected[1]["data"], "reference must respond to its input"
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps({"texts": texts, "overflow": overflow, "capacity": capacity},
                                   ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert native["source_ids"] == reference["source_ids"]
            assert native["dim"] == reference["dim"]
            assert len(native["data"]) == reference["dim"]
            np.testing.assert_allclose(native["data"], reference["data"], rtol=0, atol=case["max_abs_error"])
            if "min_cosine" in case:
                left, right = np.asarray(native["data"]), np.asarray(reference["data"])
                cosine = float(left @ right / (np.linalg.norm(left) * np.linalg.norm(right)))
                assert cosine >= case["min_cosine"], (cosine, native["source_ids"])
        assert actual[0] == actual[-1]
