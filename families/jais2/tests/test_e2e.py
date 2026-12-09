# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Jais-2-8B-Chat text continuation through the public C++ SDK."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/jais-2-8b-chat.json").read_text(encoding="utf-8"))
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
        pytest.skip("Jais 2 E2E has no explicit selection")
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


def _required_dir(name):
    raw = os.environ.get(name)
    assert raw, f"selected Jais 2 E2E requires {name}"
    directory = Path(raw)
    assert directory.is_dir(), f"{name} is not a directory: {directory}"
    return directory


@pytest.mark.parametrize("name", ["TRTMC_NATIVE_BUILD_DIR", "TRTMC_RUNTIME_ROOT"])
def test_required_directory_reports_missing_variable(monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    with pytest.raises(AssertionError, match=name):
        _required_dir(name)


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


def _check_tokenizer(build_dir, directory, prompt, output_dir):
    from tokenizers import Tokenizer

    tokenizer_path = directory / "tokenizer.json"
    reference = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = json.loads((directory / "config.json").read_text(encoding="utf-8"))["vocab_size"]
    command = [str(build_dir / "test_jais2_tokenizer_check"), str(tokenizer_path), str(vocab_size)]
    corpus = [
        prompt,
        "",
        "WE'LL I'm he's she's I'M 'ſ",
        "a" + " " * 513,
        "a  \r\nb",
        "١٢٣٤٥ 123٤٥",
        "سَلام العربية",
        "<|eot_id|>text",
        "e\u0301/é 你好🙂",
    ]
    result = subprocess.run(
        command, input=json.dumps(corpus), text=True, capture_output=True, check=True, timeout=60
    )
    actual = json.loads(result.stdout)
    expected_ids = [encoding.ids for encoding in reference.encode_batch(corpus)]
    expected = [
        {"ids": ids, "text": reference.decode(ids, skip_special_tokens=True)}
        for ids in expected_ids
    ]
    native_vocabulary = _native([*command, "--decode-vocab"])
    reference_vocabulary = reference.decode_batch([[token] for token in range(vocab_size)])
    counts = (
        (
            "Tokenizer corpus encode/decode",
            len(corpus),
            sum(a == b for a, b in zip(actual, expected, strict=True)),
        ),
        (
            "Tokenizer vocabulary decode",
            vocab_size,
            sum(a == b for a, b in zip(native_vocabulary, reference_vocabulary, strict=True)),
        ),
    )
    checks = [
        {
            "name": label,
            "label": label,
            "scope": "independent_reference",
            "actual": matched,
            "operator": "==",
            "expected": total,
            "passed": matched == total,
        }
        for label, total, matched in counts
    ]
    native_path = output_dir / "tokenizer-native.json"
    reference_path = output_dir / "tokenizer-reference.json"
    native_path.write_text(
        json.dumps({"corpus": actual, "vocabulary": native_vocabulary}, ensure_ascii=False),
        encoding="utf-8",
    )
    reference_path.write_text(
        json.dumps({"corpus": expected, "vocabulary": reference_vocabulary}, ensure_ascii=False),
        encoding="utf-8",
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Tokenizer parity",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    for check in checks:
        assert check["passed"], check


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    case = CASE

    import torch

    from tensorrt_model_connect import BuildRequest, build

    assert MANIFEST["trust_remote_code"] is False
    assert torch.cuda.is_available(), "selected Jais 2 E2E requires CUDA"
    build_dir = _required_dir("TRTMC_NATIVE_BUILD_DIR")
    runtime = _required_dir("TRTMC_RUNTIME_ROOT")
    consumer = build_dir / "test_jais2_sdk_cpp"
    assert consumer.is_file(), f"Build the test_jais2_sdk_cpp CMake target: {consumer}"
    with evidence_stage("checkpoint"):
        directory = _checkpoint_directory()
    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})
    prompt_path = ROOT / "data" / case["input_fixture"]
    prompt = json.loads(prompt_path.read_text(encoding="utf-8"))["prompt"]
    record_evidence("inputs", {"prompt": prompt, "prompt_file": prompt_path})
    with evidence_stage("tokenizer"):
        _check_tokenizer(build_dir, directory, prompt, tmp_path)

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
        command = [
            str(consumer),
            str(bundle),
            str(runtime),
            str(prompt_path),
            str(case["max_new_tokens"]),
        ]
        record_evidence("commands", {"argv": command})
        native = _native(command)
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
