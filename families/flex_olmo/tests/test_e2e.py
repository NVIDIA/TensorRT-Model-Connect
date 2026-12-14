# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned FlexOlmo checkpoint through the native Task and an independent reference."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

from families.flex_olmo.tests import reference as reference_runner
from families.flex_olmo.tests.tokenizer_check import check_tokenizer

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/flex-olmo-7x7b-1t.json").read_text(encoding="utf-8"))


def _select_case(case_name, request):
    config = request.config

    def option_names(option):
        return {name.strip() for value in config.getoption(option) for name in value.split(",") if name.strip()}

    models = option_names("--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = option_names("--e2e-testcase")
    if not models and not cases:
        pytest.skip("select FlexOlmo E2E")
    if models and not models.intersection({MANIFEST["family"], MANIFEST["name"], case_name}):
        pytest.skip(f"{case_name} was not selected")
    if cases and case_name not in cases:
        collected = {
            str(item.callspec.params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in getattr(getattr(item, "callspec", None), "params", {})
        }
        if models or not cases.intersection(collected):
            pytest.fail(f"no FlexOlmo testcase matches the requested filters: {sorted(cases)}")
        pytest.skip(f"{case_name} was not selected")


def _checkpoint():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True,
    ))


def _run(command, timeout):
    argv = [str(part) for part in command]
    record_evidence("commands", {"argv": argv})
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=timeout)


def _record_comparison(label, native_path, reference_path, comparisons):
    record_evidence("reference_comparison", {
        "label": label, "scope": "independent_reference", "enforced": True,
        "native": native_path, "reference": reference_path,
        "checks": [
            {"name": name, "label": title, "scope": "independent_reference",
             "actual": int(equal), "operator": "==", "expected": 1, "passed": equal}
            for name, title, equal in comparisons
        ],
    })


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_flex_olmo_e2e(case_name, request, tmp_path):
    _select_case(case_name, request)
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == MANIFEST["family"]
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    binary = Path(os.environ["TRTMC_BINARY"])

    requests = tmp_path / "flex-olmo-requests.json"
    requests.write_text(json.dumps([
        {"prompt": prompt, "max_new_tokens": case["max_new_tokens"]}
        for prompt in case["prompts"]
    ], ensure_ascii=False, indent=2), encoding="utf-8")
    payload = json.loads(requests.read_text(encoding="utf-8"))
    record_evidence("inputs", {
        "prompt": "\n\n".join(item["prompt"] for item in payload),
        "request_file": requests,
        "requests": payload,
    })
    record_evidence("checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]})

    with evidence_stage("native_helpers"):
        _run(["cmake", "--build", native_build, "--target", "flex_olmo_e2e", "flex_olmo_tokenizer"], 1800)
        check_tokenizer(model_dir / "tokenizer.json", native_build / "flex_olmo_tokenizer", tmp_path / "tokenizer-requests.json")

    reference_path = tmp_path / "reference.json"
    with evidence_stage("reference"):
        _run([sys.executable, reference_runner.__file__, model_dir, requests, reference_path], 2700)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    record_evidence("reference", {
        "text": "\n\n".join(item["text"] for item in reference),
        "responses": reference,
        "file": reference_path,
    })

    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir, bundle, MANIFEST["family"], MANIFEST["task"], MANIFEST["precision"],
            max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        ))

    with evidence_stage("native"):
        result = _run([
            native_build / "flex_olmo_e2e", bundle, runtime, requests, model_dir / "tokenizer.json",
            MANIFEST["max_sequence_length"],
        ], 2700)
    actual = json.loads(result.stdout.strip().splitlines()[-1])
    actual_path = tmp_path / "native.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2), encoding="utf-8")
    record_evidence("native", {
        "text": "\n\n".join(item["text"] for item in actual),
        "responses": actual,
        "file": actual_path,
    })
    assert len(actual) == len(reference) == len(payload)
    assert len({tuple(item["token_ids"]) for item in reference}) == len(payload)
    with evidence_stage("compare"):
        for item, native, expected in zip(payload, actual, reference, strict=True):
            native_ids, reference_ids = native["token_ids"], expected["token_ids"]
            native_text, reference_text = native["text"], expected["text"]
            assert 0 < len(reference_ids) <= item["max_new_tokens"] and reference_text.strip()
            native_prefix, reference_prefix = native["source_ids"], expected["source_ids"]
            _record_comparison(item["prompt"], actual_path, reference_path, [
                ("source_ids", "Exact model input token IDs", native_prefix == reference_prefix),
                ("token_ids", "Exact generated token IDs", native_ids == reference_ids),
                ("text", "Exact decoded continuation", native_text == reference_text),
            ])
            assert native_prefix == reference_prefix
            assert native_ids == reference_ids
            assert native_text == reference_text

    first = payload[0]
    with evidence_stage("cli"):
        result = _run([
            binary, "run", bundle, "--runtime-root", runtime,
            "--prompt", first["prompt"], "--max-new-tokens", first["max_new_tokens"],
        ], 2700)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        cli_path = tmp_path / "cli-native.json"
        cli_path.write_text(json.dumps(cli, ensure_ascii=False), encoding="utf-8")
        cli_ids, expected_ids = cli["token_ids"], reference[0]["token_ids"]
        cli_text, expected_text = cli["text"], reference[0]["text"]
        _record_comparison("CLI output for " + first["prompt"], cli_path, reference_path, [
            ("token_ids", "Exact CLI token IDs", cli_ids == expected_ids),
            ("text", "Exact CLI decoded continuation", cli_text == expected_text),
        ])
        assert cli_ids == expected_ids
        assert cli_text == expected_text
