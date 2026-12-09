# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the pinned checkpoint through the CLI's public TextContinuation task."""

import json
import os
from pathlib import Path
import re
import subprocess

import pytest

from tools.e2e_evidence import record_evidence


_FAMILY = "recurrent_gemma"
_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/recurrentgemma-2b-it.json").read_text(encoding="utf-8")
)
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _selection(config, option):
    return {
        name.strip()
        for value in config.getoption(option, default=[])
        for name in value.split(",")
        if name.strip()
    }


def _require_case(request, case_name):
    model_selection = _selection(request.config, "--e2e-model")
    tests = _selection(request.config, "--e2e-testcase")
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        model_selection.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not model_selection and not tests and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("real RecurrentGemma E2E requires explicit selection")
    model_matches = model_selection & ({_FAMILY, _MANIFEST["name"]} | _CASES.keys())
    if model_selection and not model_matches:
        pytest.skip("selection belongs to another family")
    candidates = (
        set(_CASES) if not model_selection or model_matches - _CASES.keys() else model_matches
    )
    if tests and not candidates & tests:
        known = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        }
        if model_selection or not tests & known:
            pytest.fail("explicit E2E selection matches no RecurrentGemma case")
    if case_name not in candidates or (tests and case_name not in tests):
        pytest.skip("case was not selected")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    from huggingface_hub import snapshot_download
    from tensorrt_model_connect.build import BuildRequest, build

    checkpoint = Path(
        snapshot_download(
            _MANIFEST["hf_id"],
            revision=_MANIFEST["hf_revision"],
            local_files_only=True,
            allow_patterns=["*.json", "tokenizer.model", "*.safetensors"],
        )
    )
    bundle = tmp_path_factory.mktemp(_FAMILY) / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=_FAMILY,
            task=_MANIFEST["task"],
            precision=_MANIFEST["precision"],
            tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
            max_sequence_length=_MANIFEST["max_sequence_length"],
        )
    )
    return checkpoint, bundle


def _restore_reference_rope(model):
    # Transformers 5.2 may leave these non-persistent buffers uninitialized
    # after the meta-device checkpoint load. Use its own RoPE initializer.
    for layer in model.model.layers:
        rope = getattr(layer.temporal_block, "rotary_emb", None)
        if rope is not None:
            frequencies, _ = rope.compute_default_rope_parameters(
                model.config, rope.inv_freq.device
            )
            rope.inv_freq.copy_(frequencies)
            rope.original_inv_freq.copy_(frequencies)


def _reference(checkpoint, prompt, max_new_tokens, chat):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    if chat:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            return_tensors="pt",
        )
    else:
        ids = tokenizer(prompt, return_tensors="pt").input_ids
    prefix = ids.to("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=False,
    )
    _restore_reference_rope(model)
    model.to("cuda").eval()
    # Full-sequence replay keeps the reference independent of our KV and recurrence buffers.
    with torch.inference_mode():
        history = prefix
        generated = []
        for _ in range(max_new_tokens):
            logits = model(history, use_cache=False, logits_to_keep=1).logits[:, -1]
            assert torch.isfinite(logits).all()
            token = logits.argmax(-1, keepdim=True)
            value = token.item()
            generated.append(value)
            if value == model.config.eos_token_id:
                break
            history = torch.cat([history, token], dim=1)
    return generated, tokenizer.decode(generated, skip_special_tokens=True)


def _matches_expected_answer(case, output):
    answer = case["expected_answer"].casefold()
    text = output["text"].strip().casefold()
    if "eos_token_id" not in case:
        return text.partition(".")[0].strip() == answer
    return (
        bool(output["token_ids"])
        and output["token_ids"][-1] == case["eos_token_id"]
        and text.removesuffix(".").strip() == answer
    )


def _record_parity(tmp_path, case, native, reference):
    paths = [tmp_path / "native.json", tmp_path / "reference.json"]
    for path, output in zip(paths, (native, reference), strict=True):
        path.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    checks = []
    for name in ("token_ids", "text"):
        equal = native[name] == reference[name]
        checks.append(
            {
                "name": name,
                "label": f"Exact {name.replace('_', ' ')} match",
                "scope": "independent_reference",
                "operator": "==",
                "actual": int(equal),
                "expected": 1,
                "passed": equal,
            }
        )
    for label, output in (("Native", native), ("Reference", reference)):
        correct = _matches_expected_answer(case, output)
        checks.append(
            {
                "name": f"{label.lower()}_expected_answer",
                "label": f"{label} answer matches {case['expected_answer']}",
                "scope": "contract",
                "operator": "==",
                "actual": correct,
                "expected": True,
                "passed": correct,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": checks,
        },
    )


@pytest.mark.e2e
@pytest.mark.parametrize("case_name", _CASES)
def test_e2e(case_name, request, tmp_path):
    _require_case(request, case_name)
    case = _CASES[case_name]
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    prompt = prompt_file.read_text(encoding="utf-8")
    chat = case.get("use_chat_template", False)
    record_evidence(
        "inputs", {"prompt": prompt, "prompt_file": prompt_file, "use_chat_template": chat}
    )
    checkpoint, bundle = request.getfixturevalue("artifacts")
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [
        str(binary),
        "run",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--task",
        _MANIFEST["task"],
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(case["max_new_tokens"]),
        "--set",
        f"use_chat_template={str(chat).lower()}",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    native_ids = output["token_ids"]
    native_text = output["text"]
    reference_ids, reference_text = _reference(checkpoint, prompt, case["max_new_tokens"], chat)
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    native = {"token_ids": native_ids, "text": native_text}
    reference = {"token_ids": reference_ids, "text": reference_text}
    _record_parity(tmp_path, case, native, reference)
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert _matches_expected_answer(case, native)
    assert _matches_expected_answer(case, reference)
