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
MANIFEST = json.loads((ROOT / "manifests/xmod-base.json").read_text())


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
    for case in MANIFEST["testcases"]:
        if model_filters and not model_filters.intersection({"xmod", MANIFEST["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select X-MOD E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_XMOD_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, texts, capacity):
    import torch
    from transformers import AutoTokenizer, XmodModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = XmodModel.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
        add_pooling_layer=False,
    ).cuda().eval()
    model.set_default_language(MANIFEST["adapter_language"])
    results = []
    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", padding="max_length", max_length=capacity).to("cuda")
        with torch.inference_mode():
            output = model(**inputs).last_hidden_state[0, 0].float().cpu().tolist()
        results.append({"source_ids": tokenizer.encode(text), "data": output, "dim": model.config.hidden_size})
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    import numpy as np
    from transformers import AutoTokenizer
    from families.xmod.tests.encoder_check import check_encoder

    assert case["reference_precision"] == "fp32"
    assert MANIFEST["adapter_language"] == "en_XX"
    check_encoder()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "xmod"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "xmod_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "xmod_e2e"
    assert consumer.is_file()
    capacity = MANIFEST["max_sequence_length"]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    boundary = " ".join(["test"] * (capacity - 2))
    overflow = boundary + " test"
    assert len(tokenizer.encode(boundary)) == capacity
    assert len(tokenizer.encode(overflow)) == capacity + 1
    texts = [*case["texts"], "▁hello", boundary, case["texts"][0]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": MANIFEST["hf_id"],
                                    "hf_revision": MANIFEST["hf_revision"]})
    with evidence_stage("reference"):
        expected = _reference(model_dir, texts, MANIFEST["max_sequence_length"])
    assert expected[0]["data"] != expected[1]["data"], "reference must respond to its input"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, MANIFEST["family"], MANIFEST["task"],
                           MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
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
        assert actual[0] == actual[-1]
