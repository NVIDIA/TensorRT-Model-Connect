# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned AFM-4.5B text continuation through the public C++ SDK."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/afm-4.5b.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]


def _require_selected(case_name, request):
    config = request.config
    testcase_filters = {
        item.strip()
        for value in config.getoption("--e2e-testcase") or ()
        for item in value.split(",")
        if item.strip()
    }
    model_filters = {
        item.strip()
        for value in config.getoption("--e2e-model") or ()
        for item in value.split(",")
        if item.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not model_filters and not testcase_filters and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Arcee E2E has no explicit selection")
    if not model_filters & {MANIFEST["family"], MANIFEST["name"], case_name} and model_filters:
        collected = set()
        for item in request.session.items:
            if not (getattr(item, "originalname", "") or "").endswith("e2e"):
                continue
            collected.add(item.path.parent.parent.name)
            collected.update(
                value
                for value in getattr(getattr(item, "callspec", None), "params", {}).values()
                if isinstance(value, str)
            )
        if not model_filters & collected:
            pytest.fail(f"Requested model does not match any collected E2E case: {model_filters}")
        pytest.skip(f"{case_name} was not selected")
    if testcase_filters and case_name not in testcase_filters:
        collected_cases = {
            str(params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        if model_filters or not testcase_filters & collected_cases:
            pytest.fail(
                f"Requested testcase does not match any selected E2E case: {testcase_filters}"
            )
        pytest.skip(f"{case_name} was not selected")


def _checkpoint_directory():
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        MANIFEST["hf_id"], "config.json", revision=MANIFEST["hf_revision"]
    )
    assert isinstance(cached, str), f"Missing pinned local checkpoint {MANIFEST['hf_id']}"
    return Path(cached).parent


def _native_dir():
    raw = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    assert raw, "selected Arcee E2E requires TRTMC_NATIVE_BUILD_DIR"
    build_dir = Path(raw)
    assert build_dir.is_dir(), build_dir
    return build_dir


def _reference(directory, prompt, count):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    assert inputs.input_ids.shape[1] > 64, "The fixture must exercise chunked prefill"
    model = (
        AutoModelForCausalLM.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=False,
        )
        .to("cuda")
        .eval()
    )
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=count)
    ids = output[0, inputs.input_ids.shape[1] :].tolist()
    return ids, tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _native(command):
    run = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    assert run.returncode == 0, run.stderr + run.stdout
    return json.loads(run.stdout)


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    case = CASE

    import torch

    from tensorrt_model_connect import BuildRequest, build

    assert MANIFEST["trust_remote_code"] is False
    assert torch.cuda.is_available(), "selected Arcee E2E requires CUDA"
    build_dir = _native_dir()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert runtime.is_dir()
    consumer = build_dir / "test_arcee_sdk_cpp"
    assert consumer.is_file(), f"Build the test_arcee_sdk_cpp CMake target: {consumer}"
    with evidence_stage("checkpoint"):
        directory = _checkpoint_directory()
    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})
    prompt_path = ROOT / "data" / case["input_fixture"]
    prompt = json.loads(prompt_path.read_text(encoding="utf-8"))["prompt"]
    record_evidence("inputs", {"prompt": prompt, "prompt_file": prompt_path})

    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    with evidence_stage("runtime"):
        native = _native(
            [
                str(consumer),
                str(bundle),
                str(runtime),
                str(prompt_path),
                str(case["max_new_tokens"]),
            ]
        )
    with evidence_stage("reference"):
        reference_ids, reference_text = _reference(directory, prompt, case["max_new_tokens"])
    record_evidence("native", native)
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "reference_ids": reference_ids,
            "reference_text": reference_text,
        },
    )
    record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_ids, native_text = native["token_ids"], native["text"]
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    comparisons = [
        {
            "label": label,
            "name": key,
            "scope": "independent_reference",
            "actual": int(actual == expected),
            "operator": "==",
            "expected": 1,
            "passed": actual == expected,
        }
        for label, key, actual, expected in (
            ("Exact generated token IDs", "token_ids", native_ids, reference_ids),
            ("Exact decoded text", "text", native_text, reference_text),
        )
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": comparisons,
        },
    )
    with evidence_stage("comparison"):
        assert reference_text.strip(), "The reference completion must contain visible text"
        assert native_ids == reference_ids
        assert native_text == reference_text
