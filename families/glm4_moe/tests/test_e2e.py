# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native GLM-4 MoE TextContinuation Task with the pinned BF16 Transformers model."""

from __future__ import annotations

import gc
import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_FAMILY = "glm4_moe"
_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "glm-4.5-air.json").read_text(encoding="utf-8")
)
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _name_set(values: list[str]) -> set[str]:
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def _require_selected(case_name: str, request: pytest.FixtureRequest) -> None:
    config = request.config
    models = _name_set(config.getoption("--e2e-model"))
    cases = _name_set(config.getoption("--e2e-testcase"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        lines = Path(models_file).read_text(encoding="utf-8").splitlines()
        models |= _name_set([line for line in lines if not line.lstrip().startswith("#")])
    if not models and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("set TRTMC_E2E=1 or select a GLM-4 MoE testcase")
    family_targets = {_FAMILY, _MANIFEST["name"], *_CASES}
    if models and models.isdisjoint(family_targets):
        pytest.skip(f"{_FAMILY} was not selected")
    model_selected_cases = (
        set(_CASES) if models & {_FAMILY, _MANIFEST["name"]} else (models & set(_CASES))
    )
    collected = {
        item.callspec.params["case_name"]
        for item in request.session.items
        if hasattr(item, "callspec")
        and isinstance(item.callspec.params.get("case_name"), str)
        and (name := getattr(item, "originalname", getattr(item, "name", "").split("[", 1)[0]))
        and name.startswith("test_")
        and name.endswith("e2e")
    }
    if cases:
        if unknown := cases - collected:
            pytest.fail(f"No collected E2E testcase matches {sorted(unknown)}")
        if models and cases.isdisjoint(_CASES):
            pytest.fail(f"No GLM-4 MoE testcase matches {sorted(cases)}")
        if model_selected_cases and model_selected_cases.isdisjoint(cases):
            pytest.fail(
                f"Empty intersection between --e2e-model {sorted(model_selected_cases)} "
                f"and --e2e-testcase {sorted(cases)}"
            )
        if case_name not in cases:
            pytest.skip(f"{case_name} was not selected")
    if model_selected_cases:
        if model_selected_cases.isdisjoint(collected & set(_CASES)):
            pytest.fail(
                f"No collected GLM-4 MoE testcase matches --e2e-model {sorted(model_selected_cases)}"
            )
        if case_name not in model_selected_cases:
            pytest.skip(f"{case_name} was not selected")


@pytest.fixture(scope="module")
def _checkpoint() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def _engine(tmp_path_factory: pytest.TempPathFactory, _checkpoint: Path) -> Path:
    bundle = tmp_path_factory.mktemp(_FAMILY) / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=_checkpoint,
            output_path=bundle,
            family=_FAMILY,
            task=_MANIFEST["task"],
            precision=_MANIFEST["precision"],
            tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
            max_sequence_length=_MANIFEST["max_sequence_length"],
        )
    )
    assert bundle.is_file() and bundle.stat().st_size > 0
    return bundle


def _run_native(bundle: Path, input_file: Path, max_new_tokens: int) -> dict:
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / "libtrtmc_model_glm4_moe.so").is_file()
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        input_file.read_text(encoding="utf-8"),
        "--max-new-tokens",
        str(max_new_tokens),
        "--temperature",
        "0",
    ]
    record_evidence("commands", {"argv": command})
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _run_sdk_consumers(
    bundle: Path, prompt: str, prompt_ids: list[int], max_new_tokens: int, tmp_path: Path
) -> dict[str, dict]:
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    token_file = tmp_path / "prompt_ids.bin"
    token_file.write_bytes(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
    outputs: dict[str, dict] = {}
    for lang, name in (("c", "test_glm4_moe_sdk_c"), ("cpp", "test_glm4_moe_sdk_cpp")):
        exe = native_build / name
        assert exe.is_file() and os.access(exe, os.X_OK), f"missing SDK consumer {exe}"
        for mode, arg in (("text", prompt), ("tokens", str(token_file))):
            run = subprocess.run(
                [
                    str(exe),
                    str(bundle),
                    str(runtime_root),
                    mode,
                    arg,
                    f"max_new_tokens={max_new_tokens}",
                    "temperature=0",
                ],
                capture_output=True,
                text=True,
                timeout=1800,
            )
            assert run.returncode == 0, run.stderr
            outputs[f"sdk_{lang}_{mode}"] = json.loads(run.stdout)
    return outputs


def _check_expected_answer(text: str, case: dict) -> bool:
    expected = " ".join(case["expected_answer"].split()).casefold()
    stripped = text.lstrip()
    head = stripped.split(case["answer_stop"], 1)[0]
    normalized = " ".join(head.split()).casefold()
    return normalized == expected


def _run_reference(
    checkpoint: Path, input_file: Path, case: dict
) -> tuple[list[int], list[int], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "selected GLM-4 MoE E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prompt = input_file.read_text(encoding="utf-8")
    tokens = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    prompt_ids = tokens["input_ids"][0].tolist()
    prefix_length = len(prompt_ids)
    assert prefix_length >= case.get("min_prompt_tokens", 1)
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, local_files_only=True
        )
        .to("cuda:0")
        .eval()
    )
    try:
        with torch.inference_mode():
            generated = model.generate(
                **tokens,
                do_sample=False,
                max_new_tokens=case["max_new_tokens"],
            )
            ids = generated[0, prefix_length:].tolist()
        return prompt_ids, ids, tokenizer.decode(ids, skip_special_tokens=True)
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("case_name", list(_CASES))
def test_glm4_moe_e2e(case_name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    _require_selected(case_name, request)
    case = _CASES[case_name]
    input_file = tmp_path / "prompt.txt"
    input_file.write_text(case["prompt"], encoding="utf-8")
    prompt = input_file.read_text(encoding="utf-8")
    record_evidence(
        "inputs",
        {
            "manifest": _MANIFEST,
            "case": case,
            "input_file": input_file,
            "prompt": prompt,
        },
    )

    with evidence_stage("build"):
        checkpoint = request.getfixturevalue("_checkpoint")
        bundle = request.getfixturevalue("_engine")
    with evidence_stage("reference"):
        prompt_ids, reference_ids, reference_text = _run_reference(checkpoint, input_file, case)
        record_evidence(
            "reference", {"reference_ids": reference_ids, "reference_text": reference_text}
        )
    with evidence_stage("native"):
        native = _run_native(bundle, input_file, case["max_new_tokens"])
        native_ids = native["token_ids"]
        native_text = native["text"]
        sdk_results = _run_sdk_consumers(
            bundle, prompt, prompt_ids, case["max_new_tokens"], tmp_path
        )
        record_evidence(
            "native",
            {
                "token_ids": native_ids,
                "text": native_text,
                **{f"{k}_ids": v["token_ids"] for k, v in sdk_results.items()},
            },
        )
    with evidence_stage("compare"):
        native_file = tmp_path / "native.txt"
        reference_file = tmp_path / "reference.txt"
        native_file.write_text(native_text, encoding="utf-8")
        reference_file.write_text(reference_text, encoding="utf-8")
        matching_tokens = sum(int(a == b) for a, b in zip(native_ids, reference_ids, strict=False))
        token_match_rate = (
            matching_tokens / max(len(native_ids), len(reference_ids))
            if (native_ids or reference_ids)
            else 0.0
        )
        text_exact = int(native_text == reference_text)
        native_answer_ok = _check_expected_answer(native_text, case)
        reference_answer_ok = _check_expected_answer(reference_text, case)
        checks = [
            {
                "name": "token_match_rate",
                "label": "Greedy token ID exact match rate",
                "scope": "independent_reference",
                "actual": token_match_rate,
                "operator": "==",
                "expected": 1.0,
                "passed": native_ids == reference_ids and len(reference_ids) > 0,
            },
            {
                "name": "text_exact",
                "label": "Decoded text exact match",
                "scope": "independent_reference",
                "actual": text_exact,
                "operator": "==",
                "expected": 1,
                "passed": native_text == reference_text,
            },
            {
                "name": "expected_answer_exact",
                "label": "Expected answer exact match (native and reference)",
                "scope": "independent_reference",
                "actual": int(native_answer_ok and reference_answer_ok),
                "operator": "==",
                "expected": 1,
                "passed": native_answer_ok and reference_answer_ok,
            },
        ]
        for key, sdk_out in sdk_results.items():
            sdk_match = sdk_out["token_ids"] == native_ids and sdk_out["text"] == native_text
            checks.append(
                {
                    "name": f"{key}_exact",
                    "label": f"{key} exact parity with CLI",
                    "scope": "independent_reference",
                    "actual": int(sdk_match),
                    "operator": "==",
                    "expected": 1,
                    "passed": sdk_match,
                }
            )
        record_evidence(
            "reference_comparison",
            {
                "label": case_name,
                "scope": "independent_reference",
                "enforced": True,
                "native": native_file,
                "reference": reference_file,
                "checks": checks,
            },
        )
        assert 0 < len(reference_ids) <= case["max_new_tokens"]
        assert reference_answer_ok, (
            f"reference text {reference_text!r} does not match expected {case['expected_answer']!r}"
        )
        assert native_answer_ok, (
            f"native text {native_text!r} does not match expected {case['expected_answer']!r}"
        )
        for key, sdk_out in sdk_results.items():
            assert sdk_out["token_ids"] == native_ids, f"{key} token_ids mismatch"
            assert sdk_out["text"] == native_text, f"{key} text mismatch"
        assert native_ids == reference_ids
        assert native_text == reference_text
