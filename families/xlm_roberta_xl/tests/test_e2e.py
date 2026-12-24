# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned XLM-RoBERTa-XL checkpoint -> TensorRT bundle -> native Task -> first-token encoding."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
# Every manifest pins the same checkpoint; they differ in build precision and tolerance.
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
        if model_filters and not model_filters.intersection({"xlm_roberta_xl", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select XLM-RoBERTa-XL E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_XLM_ROBERTA_XL_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    manifest = MANIFESTS[0]
    assert all((item["hf_id"], item["hf_revision"]) == (manifest["hf_id"], manifest["hf_revision"])
               for item in MANIFESTS)
    return Path(snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, texts, capacity):
    import torch
    from tokenizers import Tokenizer
    from transformers import XLMRobertaXLModel

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # The bundle carries this serialized checkpoint tokenizer. The Transformers
    # convenience class constructs a different whitespace pre-tokenizer.
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    model = XLMRobertaXLModel.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
        add_pooling_layer=False,
    ).cuda().eval()
    results = []
    for text in texts:
        ids = tokenizer.encode(text).ids
        assert len(ids) <= capacity
        padding = capacity - len(ids)
        token_ids = torch.tensor([ids + [model.config.pad_token_id] * padding], device="cuda")
        attention_mask = torch.tensor([[1] * len(ids) + [0] * padding], device="cuda")
        with torch.inference_mode():
            output = model(input_ids=token_ids, attention_mask=attention_mask).last_hidden_state[0, 0]
        results.append({"source_ids": ids, "data": output.float().cpu().tolist(), "dim": model.config.hidden_size})
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    import numpy as np
    from families.xlm_roberta_xl.tests.encoder_check import check_encoder

    assert case["reference_precision"] == "fp32"
    check_encoder()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "xlm_roberta_xl"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "xlm_roberta_xl_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "xlm_roberta_xl_e2e"
    assert consumer.is_file()
    texts = [*case["texts"], "Hello  ", " ", "one <mask> two", case["texts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"],
                                    "hf_revision": manifest["hf_revision"]})
    with evidence_stage("reference"):
        expected = _reference(model_dir, texts, manifest["max_sequence_length"])
    assert expected[0]["data"] != expected[1]["data"], "reference must respond to its input"
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps(texts, ensure_ascii=False))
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
