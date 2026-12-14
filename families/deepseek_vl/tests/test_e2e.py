# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact-checkpoint native image-to-text verification through the public CLI."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.e2e_evidence import record_evidence

from .reference import compare_inputs, generate

TESTS = Path(__file__).resolve().parent
MANIFEST = json.loads((TESTS / "manifests" / "deepseek-vl-1.3b-chat.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _selection(config, name):
    return {
        item.strip()
        for value in config.getoption(name, default=[]) or []
        for item in str(value).split(",") if item.strip()
    }


def _require_selected(request, case):
    models = _selection(request.config, "--e2e-model")
    tests = _selection(request.config, "--e2e-testcase")
    family_names = {"deepseek_vl", MANIFEST["name"], MANIFEST["hf_id"]}
    file = request.config.getoption("--e2e-models-file", default=None)
    if file:
        models.update(line for raw in Path(file).read_text().splitlines()
                      if (line := raw.strip()) and not line.startswith("#"))
    local_models = family_names | CASES.keys()
    local_prefixes = ("deepseek_vl", "deepseek-vl-1.3b",
                      "deepseek-community/deepseek-vl-1.3b", "deepseek-ai/deepseek-vl-1.3b")
    unknown_models = {name for name in models - local_models if name.startswith(local_prefixes)}
    if unknown_models:
        pytest.fail(f"Unknown DeepSeek-VL E2E model selection: {sorted(unknown_models)}")
    selected_models = CASES.keys() if not models or models.intersection(family_names) else CASES.keys() & models
    selected_cases = selected_models & tests if tests else selected_models
    if tests and not selected_cases:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and (getattr(item, "originalname", "") or "").endswith("e2e")
        }
        if models.intersection(local_models) or not models and not tests.intersection(collected):
            pytest.fail(f"No testcase matches DeepSeek-VL selection: {sorted(tests)}")
    if case not in selected_cases:
        pytest.skip("Another E2E model or testcase was selected")
    if not models and not tests and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Select the DeepSeek-VL E2E explicitly")


def _path(env, directory=False):
    value = os.environ.get(env)
    assert value, f"Set {env} to run the DeepSeek-VL checkpoint tests"
    path = Path(value).resolve()
    assert path.is_dir() if directory else path.is_file(), path
    return path


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    from huggingface_hub import hf_hub_download

    config = hf_hub_download(
        MANIFEST["hf_id"], filename="config.json", revision=MANIFEST["hf_revision"], local_files_only=True,
    )
    checkpoint = Path(config).parent
    target = tmp_path_factory.mktemp("deepseek-vl-build") / MANIFEST["bundle"]
    command = [
        sys.executable, "-m", "tensorrt_model_connect", "build", checkpoint,
        "--precision", MANIFEST["precision"], "--max-sequence-length", str(MANIFEST["max_sequence_length"]),
        "--tensor-parallel-size", str(MANIFEST["tensor_parallel_size"]), "--output", target,
    ]
    with target.with_suffix(".log").open("w") as log:
        assert subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=10800).returncode == 0, log.name
    return checkpoint, target


def _record_comparison(label, native, reference, matches, contracts=None):
    record_evidence("reference_comparison", {
        "label": label,
        "scope": "independent_reference",
        "enforced": True,
        "native": native,
        "reference": reference,
        "checks": [
            {
                "name": name, "label": name.replace("_", " "),
                "scope": scope, "actual": int(passed), "operator": "==", "expected": 1, "passed": passed,
            }
            for scope, checks in (("independent_reference", matches), ("contract", contracts or {}))
            for name, passed in checks.items()
        ],
    })
    assert all(matches.values()), matches
    if contracts:
        assert all(contracts.values()), contracts


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@pytest.mark.parametrize("case_name", list(CASES))
def test_e2e(request, case_name, tmp_path):
    _require_selected(request, case_name)
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    checkpoint, model_bundle = request.getfixturevalue("bundle")
    binary = _path("TRTMC_BINARY")
    runtime = _path("TRTMC_RUNTIME_ROOT", directory=True)
    native_build = _path("TRTMC_NATIVE_BUILD_DIR", directory=True)
    case = CASES[case_name]
    image = TESTS / case["test_image"]
    prompt = case["prompt"]
    processor = AutoProcessor.from_pretrained(checkpoint, use_fast=False, local_files_only=True)
    record_evidence("inputs", {"prompt": prompt, "image": image})
    with Image.open(image) as source:
        pixels = source.convert("RGB")
        for comparison in compare_inputs(
            native_build / "deepseek_vl_inputs", checkpoint, processor, pixels, prompt, tmp_path,
        ):
            _record_comparison(*comparison)
        reference_ids, reference_text = generate(checkpoint, processor, pixels, prompt, case["max_new_tokens"], "cuda")
    torch.cuda.empty_cache()
    command = [
        binary, "run", model_bundle, "--runtime-root", runtime, "--image", image, "--prompt", prompt,
        "--max-new-tokens", str(case["max_new_tokens"]), "--temperature", "0",
    ]
    actual = json.loads(subprocess.check_output(command, timeout=1200))
    native_ids, native_text = actual["token_ids"], actual["text"]
    reference = {"reference_text": reference_text, "reference_ids": reference_ids}
    report_native = tmp_path / "native.json"
    report_reference = tmp_path / "reference.json"
    report_native.write_text(json.dumps(actual))
    report_reference.write_text(json.dumps(reference))
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", reference)
    record_evidence("thresholds", {"expected_word": case["expected_word"]})

    matches = {
        "cli_tokens": native_ids == reference_ids,
        "cli_text": native_text == reference_text,
    }
    contracts = {
        "native_expected_word": native_text.strip().casefold().removesuffix(".") == case["expected_word"],
        "reference_expected_word": reference_text.strip().casefold().removesuffix(".") == case["expected_word"],
    }
    for language in ("c", "cpp"):
        result_file = tmp_path / f"sdk-{language}.json"
        consumer = native_build / f"test_deepseek_vl_sdk_{language}"
        subprocess.run([consumer, model_bundle, runtime, image, prompt,
                        str(case["max_new_tokens"]), result_file], check=True, timeout=1800)
        sdk = json.loads(result_file.read_bytes())
        record_evidence(f"sdk_{language}", result_file)
        matches[f"sdk_{language}_tokens"] = sdk["token_ids"] == reference_ids
        matches[f"sdk_{language}_text"] = sdk["text"] == reference_text
        contracts[f"sdk_{language}_result_retained"] = sdk["result_retained_after_model_release"] is True
        if language == "cpp":
            contracts["sdk_cpp_repeat_matches"] = sdk["repeat_matches"] is True
            contracts["sdk_cpp_rejection_recovery"] = sdk["rejection_recovery"] is True
    _record_comparison(
        "Native CLI and SDK generation matches Transformers", report_native, report_reference, matches, contracts,
    )
