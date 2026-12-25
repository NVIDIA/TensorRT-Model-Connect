# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Helium-1 Preview 2B text continuation through the public C++ SDK.

Every manifest in ``manifests`` is a case. A case without ``logit_margin`` needs the exact
greedy token IDs and text of the Transformers BF16 model. A case with ``logit_margin`` (the FP8
build, whose rounding can flip a near tie) instead needs every generated token to be within
that margin of the Transformers model's largest logit given the same prefix, and at least
``min_equal_tokens`` tokens equal to its greedy tokens at the same position.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest

from families.helium.tests.test_tokenizer import assert_tokenizer_parity
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/helium-1-preview-2b.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _can_run(item):
    for mark in item.iter_markers():
        if mark.name == "skip":
            return False
        if mark.name == "skipif" or (mark.name == "xfail" and mark.kwargs.get("run") is False):
            # An unevaluated string condition cannot establish that a case will run.
            if any(mark.args or (mark.kwargs.get("condition", True),)):
                return False
    return True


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
        pytest.skip("Helium E2E has no explicit selection")
    manifest = CASES.get(case_name, (MANIFEST, CASE))[0]
    current_models = {manifest["family"], manifest["name"], case_name}
    matches_model = not model_filters or bool(model_filters & current_models)
    if matches_model and (not testcase_filters or case_name in testcase_filters):
        return

    for item in request.session.items:
        if not (getattr(item, "originalname", "") or "").endswith("e2e"):
            continue
        if not _can_run(item):
            continue
        family = item.path.parent.parent.name
        if not testcase_filters and family in model_filters:
            pytest.skip(f"{case_name} was not selected")
        callspec = getattr(item, "callspec", None)
        params = getattr(callspec, "params", {})
        collected_ids = {
            value
            for value in (params.get("case_name"), getattr(callspec, "id", None))
            if isinstance(value, str)
        }
        if testcase_filters and not testcase_filters & collected_ids:
            continue
        if not model_filters or model_filters & ({family} | collected_ids):
            pytest.skip(f"{case_name} was not selected")
        if (
            isinstance(params.get("case_name"), str)
            and not testcase_filters
            and not matches_model
            and family != MANIFEST["family"]
        ):
            # Model-only aliases belong to the foreign module that collected
            # the runnable case. Joint filters require a positive match above.
            pytest.skip(f"{case_name} was not selected")
    pytest.fail(
        f"Requested model/testcase filters do not match any collected E2E case: "
        f"{model_filters}, {testcase_filters}. Use family or exact testcase IDs in combined filters."
    )


def _checkpoint_directory():
    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(
        MANIFEST["hf_id"], "config.json", revision=MANIFEST["hf_revision"]
    )
    assert isinstance(cached, str), f"Missing pinned local checkpoint {MANIFEST['hf_id']}"
    return Path(cached).parent


def _native_dir():
    raw = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    assert raw, "selected Helium E2E requires TRTMC_NATIVE_BUILD_DIR"
    build_dir = Path(raw)
    assert build_dir.is_dir(), build_dir
    return build_dir


def _reference(directory, prompt, count, native_ids=None):
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    checkpoint_tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    assert inputs.input_ids[0].tolist() == checkpoint_tokenizer.encode(prompt).ids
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
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH), torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=count)
    ids = output[0, inputs.input_ids.shape[1] :].tolist()
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    assert text == checkpoint_tokenizer.decode(ids, skip_special_tokens=True)
    gaps = None
    if native_ids is not None:
        # The model's largest logit minus the logit of each native token, given the same prefix.
        prompt_ids = inputs.input_ids[0].tolist()
        sequence = torch.tensor([prompt_ids + list(native_ids)], device="cuda")
        with (
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
            torch.inference_mode(),
        ):
            logits = model(sequence, use_cache=False).logits[0, len(prompt_ids) - 1 : -1].float()
        chosen = logits.gather(1, torch.tensor(native_ids, device="cuda")[:, None])[:, 0]
        gaps = (logits.max(-1).values - chosen).tolist()
    return ids, text, gaps


def _native(command):
    run = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    assert run.returncode == 0, run.stderr + run.stdout
    return json.loads(run.stdout)


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    manifest, case = CASES[case_name]

    import torch

    from tensorrt_model_connect import BuildRequest, build

    assert manifest["trust_remote_code"] is False
    assert torch.cuda.is_available(), "selected Helium E2E requires CUDA"
    build_dir = _native_dir()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert runtime.is_dir()
    consumer = build_dir / "test_helium_sdk_cpp"
    assert consumer.is_file(), f"Build the test_helium_sdk_cpp CMake target: {consumer}"
    with evidence_stage("checkpoint"):
        directory = _checkpoint_directory()
    assert_tokenizer_parity(
        build_dir / "test_helium_tokenizer_check", directory / "tokenizer.json", tmp_path
    )
    record_evidence("checkpoint", {"id": manifest["hf_id"], "revision": manifest["hf_revision"]})
    prompt_path = ROOT / "data" / case["input_fixture"]
    actual_input = tmp_path / prompt_path.name
    actual_input.write_bytes(prompt_path.read_bytes())
    fixture = json.loads(actual_input.read_text(encoding="utf-8"))
    prompt = fixture["prompt"]
    expected_first_line = fixture["expected_first_line"]
    record_evidence(
        "inputs",
        {"prompt": prompt, "prompt_file": actual_input, "expected_first_line": expected_first_line},
    )

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )
    with evidence_stage("runtime"):
        native = _native(
            [
                str(consumer),
                str(bundle),
                str(runtime),
                str(actual_input),
                str(case["max_new_tokens"]),
            ]
        )
    cli = Path(os.environ["TRTMC_BINARY"])
    assert cli.is_file(), cli
    with evidence_stage("cli"):
        cli_output = _native(
            [
                str(cli),
                "run",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--task",
                manifest["task"],
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(case["max_new_tokens"]),
            ]
        )
    record_evidence("native", native)
    record_evidence("cli_output", cli_output)
    margin = case.get("logit_margin")
    native_ids, native_text = native["token_ids"], native["text"]
    with evidence_stage("reference"):
        reference_ids, reference_text, gaps = _reference(
            directory, prompt, case["max_new_tokens"], None if margin is None else native_ids
        )
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "reference_ids": reference_ids,
            "reference_text": reference_text,
        },
    )
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    expected_answer = expected_first_line.strip().casefold()
    native_answer = native_text.partition("\n")[0].strip().casefold()
    reference_answer = reference_text.partition("\n")[0].strip().casefold()
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    if margin is None:
        record_evidence(
            "thresholds",
            {
                "token_ids": "exact",
                "text": "exact",
                "native_answer": "exact (first line, stripped, casefolded)",
                "reference_answer": "exact (first line, stripped, casefolded)",
            },
        )
        expected_ids, expected_text = reference_ids, reference_text
        checks = [
            ("Exact generated token IDs", "token_ids", native_ids == reference_ids),
            ("Exact decoded text", "text", native_text == reference_text),
        ]
    else:
        equal = sum(a == b for a, b in zip(native_ids, reference_ids, strict=False))
        minimum = case.get("min_equal_tokens", 0)
        print(
            f"Helium logit margin: largest gap {max(gaps):.4g} (bound {margin}), "
            f"{equal}/{len(gaps)} tokens equal to the reference greedy tokens (minimum {minimum})"
        )
        record_evidence(
            "thresholds",
            {
                "logit_margin": margin,
                "min_equal_tokens": minimum,
                "native_answer": "exact (first line, stripped, casefolded)",
                "reference_answer": "exact (first line, stripped, casefolded)",
            },
        )
        record_evidence("logit_margin", {"gaps": gaps, "equal_tokens": equal})
        expected_ids, expected_text = native_ids, native_text
        checks = [
            ("Every token within the logit margin", "logit_margin", max(gaps) <= margin),
            ("Enough tokens equal the reference", "equal_tokens", equal >= minimum),
        ]
    checks += [
        ("CLI token IDs", "cli_token_ids", cli_output["token_ids"] == expected_ids),
        ("CLI decoded text", "cli_text", cli_output["text"] == expected_text),
        ("Exact native first line", "native_answer", native_answer == expected_answer),
        ("Exact reference first line", "reference_answer", reference_answer == expected_answer),
    ]
    comparisons = [
        {
            "label": label,
            "name": key,
            "scope": "independent_reference",
            "actual": int(passed),
            "operator": "==",
            "expected": 1,
            "passed": passed,
        }
        for label, key, passed in checks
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
        assert all(passed for _, _, passed in checks), [k for _, k, ok in checks if not ok]
