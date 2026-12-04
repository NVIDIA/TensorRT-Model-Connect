# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native TextContinuation Task with the pinned FP16 Transformers model."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_FAMILY = "cohere"
_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "c4ai-command-r-v01.json").read_text(encoding="utf-8")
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
        pytest.skip("set TRTMC_E2E=1 or select a Cohere testcase")
    if models and models.isdisjoint((_FAMILY, _MANIFEST["name"])):
        pytest.skip(f"{_FAMILY} was not selected")
    if cases:
        collected = {
            item.callspec.params["case_name"]
            for item in request.session.items
            if hasattr(item, "callspec") and isinstance(item.callspec.params.get("case_name"), str)
        }
        if unknown := cases - collected:
            pytest.fail(f"No collected E2E testcase matches {sorted(unknown)}")
        if models and cases.isdisjoint(_CASES):
            pytest.fail(f"No Cohere testcase matches {sorted(cases)}")
        if case_name not in cases:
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
            task="text_continuation",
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
    assert (runtime_root / "libtrtmc_model_cohere.so").is_file()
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
    result = subprocess.run(command, capture_output=True, text=True, timeout=3600)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _run_reference(checkpoint: Path, input_file: Path, case: dict) -> tuple[list[int], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "selected Cohere E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prompt = input_file.read_text(encoding="utf-8")
    # The tokenizer's single-sequence template prepends <BOS_TOKEN>, as the native runtime does.
    tokens = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    assert tokens["input_ids"][0, 0].item() == tokenizer.bos_token_id
    prefix_length = tokens["input_ids"].shape[1]
    assert prefix_length >= case.get("min_prompt_tokens", 1)
    model = (
        AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.float16, local_files_only=True)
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
        return ids, tokenizer.decode(ids, skip_special_tokens=True)
    finally:
        del model
        torch.cuda.empty_cache()


@pytest.mark.parametrize("case_name", list(_CASES))
def test_cohere_e2e(case_name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    _require_selected(case_name, request)
    case = _CASES[case_name]
    input_file = tmp_path / "prompt.txt"
    input_file.write_text(case["prompt"], encoding="utf-8")
    record_evidence(
        "inputs",
        {
            "manifest": _MANIFEST,
            "case": case,
            "input_file": input_file,
            "prompt": input_file.read_text(encoding="utf-8"),
        },
    )

    with evidence_stage("build"):
        checkpoint = request.getfixturevalue("_checkpoint")
        bundle = request.getfixturevalue("_engine")
    with evidence_stage("native"):
        native = _run_native(bundle, input_file, case["max_new_tokens"])
        native_ids = native["token_ids"]
        native_text = native["text"]
        record_evidence("native", {"token_ids": native_ids, "text": native_text})
    with evidence_stage("reference"):
        reference_ids, reference_text = _run_reference(checkpoint, input_file, case)
        record_evidence(
            "reference", {"reference_ids": reference_ids, "reference_text": reference_text}
        )
    with evidence_stage("compare"):
        assert 0 < len(reference_ids) <= case["max_new_tokens"]
        assert native_ids == reference_ids
        assert native_text == reference_text
