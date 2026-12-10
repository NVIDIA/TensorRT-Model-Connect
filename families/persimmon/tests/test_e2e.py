# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline CausalLM parity through CLI, C, and C++."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence
from families.persimmon.tests.test_tokenizer import reference_prompt_ids, tokenizer_parity

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/persimmon-8b-base.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _selection(config, flag):
    return {
        name.strip()
        for value in config.getoption(flag)
        for name in value.split(",")
        if name.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _selection(config, "--e2e-model")
    cases = _selection(config, "--e2e-testcase")
    if selection_file := config.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(selection_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    family_selected = bool(models & {MANIFEST["family"], MANIFEST["name"]})
    selected = [
        name
        for name in CASES
        if (not models or family_selected or name in models) and (not cases or name in cases)
    ]
    if (
        family_selected or any(name.startswith("persimmon-") for name in (cases | models))
    ) and not selected:
        raise pytest.UsageError("Persimmon selection matched no testcase")
    if cases and not selected and not models:
        selected = [None]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    assert MANIFEST["trust_remote_code"] is False
    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundle(checkpoint, tmp_path_factory):
    from tensorrt_model_connect import BuildRequest, build

    executable = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_persimmon_tokenizer_probe"
    with evidence_stage("tokenizer"):
        subprocess.run(
            [sys.executable, str(ROOT / "check_tokenizer_native.py"), str(executable)],
            check=True,
            timeout=60,
        )
        tokenizer_parity(executable, checkpoint / "tokenizer.model")
    output = tmp_path_factory.mktemp("persimmon-bundle") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=output,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return output


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from sentencepiece import SentencePieceProcessor
    from transformers import PersimmonConfig, PersimmonForCausalLM

    tokenizer = SentencePieceProcessor(model_file=str(checkpoint / "tokenizer.model"))
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config = PersimmonConfig.from_dict(raw)
    assert config.rope_parameters["rope_theta"] == raw["rope_theta"]
    assert config.rope_parameters["partial_rotary_factor"] == 0.5
    model, diagnostics = PersimmonForCausalLM.from_pretrained(
        checkpoint,
        config=config,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    assert not any(
        diagnostics.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
    )
    return model.eval(), tokenizer


def _reference_answer(reference, prompt_path, maximum):
    import torch

    model, tokenizer = reference
    config = model.config
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        model.to("cuda")
        prompt = prompt_path.read_bytes().decode("utf-8")
        ids = reference_prompt_ids(tokenizer, prompt, config.bos_token_id)
        source = torch.tensor([ids], device="cuda")
        with torch.inference_mode():
            result = model.generate(
                input_ids=source,
                attention_mask=torch.ones_like(source),
                do_sample=False,
                pad_token_id=config.eos_token_id,
                max_new_tokens=maximum,
            )
        tokens = result[0, len(ids) :].tolist()
        text = tokenizer.decode(
            [item for item in tokens if item not in {config.eos_token_id, tokenizer.unk_id()}]
        )
        return {"token_ids": tokens, "text": text}
    finally:
        model.to("cpu")
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision(previous)


def _native(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=900, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _compare(metric, actual, expected):
    return {
        "name": metric,
        "scope": "independent_reference",
        "actual": int(actual == expected),
        "operator": "==",
        "expected": 1,
        "passed": actual == expected,
    }


def _answer_matches(text, expected):
    return text.strip().rstrip(".,").casefold() == expected.casefold()


@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name, request, tmp_path):
    if case_name is None:
        requested = _selection(request.config, "--e2e-testcase")
        collected = set()
        for item in request.session.items:
            params = getattr(getattr(item, "callspec", None), "params", {})
            candidate = params.get("case_name")
            if isinstance(candidate, str):
                collected.add(candidate)
        if not requested & collected:
            pytest.fail(f"No collected E2E testcase matches {sorted(requested)}")
        pytest.skip("The selected testcase belongs to another collected family")
    case = CASES[case_name]
    bundle = request.getfixturevalue("bundle")
    authored_prompt = ROOT / "data" / case["input_fixture"]
    prompt_path = tmp_path / authored_prompt.name
    # The final newline terminates the fixture file. The retained case input
    # starts the model continuation immediately after the prompt text.
    prompt_path.write_bytes(authored_prompt.read_bytes().removesuffix(b"\n"))
    prompt = prompt_path.read_bytes().decode("utf-8")
    maximum = str(case["max_new_tokens"])
    record_evidence(
        "inputs", {"prompt": prompt, "prompt_file": prompt_path, "max_new_tokens": int(maximum)}
    )
    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})
    runtime = os.environ["TRTMC_RUNTIME_ROOT"]
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    args = [str(bundle), runtime, str(prompt_path), maximum]
    with evidence_stage("native"):
        native = _native(
            [
                os.environ["TRTMC_BINARY"],
                "run",
                str(bundle),
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--max-new-tokens",
                maximum,
            ]
        )
        sdk_cpp = _native([str(native_build / "test_persimmon_sdk_cpp"), *args])
        sdk_c = _native([str(native_build / "test_persimmon_sdk_c"), *args])
    record_evidence("native", native)
    with evidence_stage("reference"):
        reference = _reference_answer(
            request.getfixturevalue("reference"), prompt_path, int(maximum)
        )
    record_evidence(
        "reference", {"reference_ids": reference["token_ids"], "reference_text": reference["text"]}
    )
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    expected = case["expected_answer"]
    checks = [
        _compare("cli_tokens", native["token_ids"], reference["token_ids"]),
        _compare("cli_text", native["text"], reference["text"]),
        _compare("cpp_tokens", sdk_cpp["token_ids"], reference["token_ids"]),
        _compare("cpp_text", sdk_cpp["text"], reference["text"]),
        _compare("c_tokens", sdk_c, reference["token_ids"]),
        _compare("native_answer", _answer_matches(native["text"], expected), True),
        _compare("reference_answer", _answer_matches(reference["text"], expected), True),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy Persimmon continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert all(check["passed"] for check in checks), (checks, native, reference, sdk_cpp, sdk_c)
