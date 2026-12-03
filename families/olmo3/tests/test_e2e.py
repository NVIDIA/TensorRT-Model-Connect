# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline BF16 parity through the public TextContinuation CLI."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


_FAMILY = "olmo3"
_TEST_DIR = Path(__file__).resolve().parent
_MANIFEST = json.loads((_TEST_DIR / "manifests" / "olmo-3-7b-instruct.json").read_text())
_CASES = {case["name"]: (_MANIFEST, case) for case in _MANIFEST["testcases"]}


def _csv_values(values: list[str]) -> set[str]:
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    """Names selected by --e2e-model or --e2e-models-file, and testcases selected by --e2e-testcase."""
    models = _csv_values(config.getoption("--e2e-model", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        path = Path(models_file)
        assert path.is_file(), f"E2E models file does not exist: {path}"
        models |= {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    testcases = _csv_values(config.getoption("--e2e-testcase", default=[]) or [])
    return models, testcases


def _collected_cases(items) -> set[str]:
    """The E2E cases of every family collected in this session: the ``case_name`` parameter of each ``test_*e2e``
    item, which the shared evidence recorder and CI's JUnit check also read."""
    cases = set()
    for item in items:
        parameters = getattr(getattr(item, "callspec", None), "params", {})
        if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "") and "case_name" in parameters:
            cases.add(str(parameters["case_name"]))
    return cases


def _require_selected(case_name: str, manifest: dict, config, collected: set[str]) -> None:
    models, testcases = _selection(config)
    if os.environ.get("TRTMC_E2E") != "1" and not (models or testcases):
        pytest.skip("real family E2E requires TRTMC_E2E=1 or an explicit E2E selection")
    if models and not ({_FAMILY, manifest["name"], case_name} & models):
        pytest.skip(f"{case_name} was not selected")
    if testcases and case_name not in testcases:
        # Testcases narrow the selection. When they share no case with what --e2e-model selects in this family, or,
        # without --e2e-model, with the E2E cases collected in this session, the selection is wrong, and it must not
        # pass by running none. A testcase of another family collected in this session skips here.
        selected = {name for name, (other, _) in _CASES.items() if {_FAMILY, other["name"], name} & models}
        if models and not selected & testcases:
            pytest.fail(
                f"--e2e-testcase {sorted(testcases)} matches none of the selected {_FAMILY} cases: {sorted(selected)}"
            )
        if not models and not testcases & collected:
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no E2E case collected in this session")
        pytest.skip(f"{case_name} was not selected")


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="module")
def _bundle(tmp_path_factory):
    from tensorrt_model_connect.build import BuildRequest, build

    assert _MANIFEST["tensor_parallel_size"] == 1
    model_dir = _checkpoint(_MANIFEST)
    path = tmp_path_factory.mktemp("olmo3-bundles") / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=path,
            family=_FAMILY,
            task=_MANIFEST["task"],
            precision=_MANIFEST["precision"],
            max_sequence_length=_MANIFEST["max_sequence_length"],
        )
    )
    assert path.is_file() and path.stat().st_size > 0
    return path, model_dir


def _native(bundle: Path, case: dict, prompt: str) -> dict:
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / "libtrtmc_model_olmo3.so").is_file()
    command = [
        str(binary), "run", str(bundle), "--runtime-root", str(runtime_root),
        "--prompt", prompt, "--max-new-tokens", str(case["max_new_tokens"]),
        "--temperature", "0", "--use-chat-template", str(case["use_chat_template"]).lower(),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _reference(model_dir: Path, case: dict, prompt: str) -> tuple[str, list[int], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "Selected Olmo 3 E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    rendered = (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        if case["use_chat_template"]
        else prompt
    )
    inputs = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("cuda")
    try:
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                use_cache=True,
                temperature=None,
                top_p=None,
                max_new_tokens=case["max_new_tokens"],
            )
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
    finally:
        del model
        torch.cuda.empty_cache()
    return tokenizer.decode(ids, skip_special_tokens=True), ids, rendered


def _record_comparison(tmp_path, native, reference, expected):
    scope = "independent_reference"
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "transformers.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    checks = (
        ("token_ids", "Greedy token IDs equal Transformers", scope, native["token_ids"] == reference["token_ids"]),
        ("decoded_text", "Decoded text equals Transformers", scope, native["text"] == reference["text"]),
        ("expected_answer", "Continuation answers the prompt", "contract", native["text"].strip().casefold() == expected.casefold()),
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Olmo 3 greedy continuation",
            "scope": scope,
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name, "label": label, "scope": check_scope, "actual": int(equal),
                    "operator": "==", "expected": 1, "passed": equal,
                }
                for name, label, check_scope, equal in checks
            ],
        },
    )


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    manifest, case = _CASES[case_name]
    _require_selected(case_name, manifest, request.config, _collected_cases(request.session.items))
    path = _TEST_DIR / "data" / case["prompt_file"]
    prompt = path.read_bytes().decode("utf-8").removesuffix("\n")
    fed_file = tmp_path / path.name
    fed_file.write_bytes(prompt.encode("utf-8"))
    prompt = fed_file.read_bytes().decode("utf-8")
    record_evidence("inputs", {"prompt": prompt, "prompt_file": fed_file, "max_new_tokens": case["max_new_tokens"]})
    with evidence_stage("build"):
        bundle, model_dir = request.getfixturevalue("_bundle")
    with evidence_stage("native"):
        native = _native(bundle, case, prompt)
    with evidence_stage("reference"):
        reference_text, reference_ids, rendered = _reference(model_dir, case, prompt)
    native_ids, native_text = native["token_ids"], native["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    record_evidence("diagnostics", {"rendered_prompt": rendered})
    _record_comparison(
        tmp_path, {"text": native_text, "token_ids": native_ids},
        {"text": reference_text, "token_ids": reference_ids}, case["expected"],
    )
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert native_text.strip().casefold() == case["expected"].casefold()
