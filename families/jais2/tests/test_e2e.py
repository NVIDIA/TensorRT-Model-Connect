# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Jais-2-8B-Chat text continuation through the public C++ SDK.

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

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/jais-2-8b-chat.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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
    manifest = CASES.get(case_name, (MANIFEST, CASE))[0]
    if not model_filters & {manifest["family"], manifest["name"], case_name} and model_filters:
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


def _reference(directory, prompt, count, native_ids=None):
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
    text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    gaps = None
    if native_ids is not None:
        # The model's largest logit minus the logit of each native token, given the same prefix.
        prompt_ids = inputs.input_ids[0].tolist()
        sequence = torch.tensor([prompt_ids + list(native_ids)], device="cuda")
        with torch.inference_mode():
            logits = model(sequence, use_cache=False).logits[0, len(prompt_ids) - 1 : -1].float()
        chosen = logits.gather(1, torch.tensor(native_ids, device="cuda")[:, None])[:, 0]
        gaps = (logits.max(-1).values - chosen).tolist()
    return ids, text, gaps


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
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(case_name, request, tmp_path):
    _require_selected(case_name, request)
    manifest, case = CASES[case_name]

    import torch

    from tensorrt_model_connect import BuildRequest, build

    assert manifest["trust_remote_code"] is False
    assert torch.cuda.is_available(), "selected Jais 2 E2E requires CUDA"
    build_dir = _required_dir("TRTMC_NATIVE_BUILD_DIR")
    runtime = _required_dir("TRTMC_RUNTIME_ROOT")
    consumer = build_dir / "test_jais2_sdk_cpp"
    assert consumer.is_file(), f"Build the test_jais2_sdk_cpp CMake target: {consumer}"
    with evidence_stage("checkpoint"):
        directory = _checkpoint_directory()
    record_evidence("checkpoint", {"id": manifest["hf_id"], "revision": manifest["hf_revision"]})
    prompt_path = ROOT / "data" / case["input_fixture"]
    prompt = json.loads(prompt_path.read_text(encoding="utf-8"))["prompt"]
    record_evidence("inputs", {"prompt": prompt, "prompt_file": prompt_path})
    with evidence_stage("tokenizer"):
        _check_tokenizer(build_dir, directory, prompt, tmp_path)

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
        command = [
            str(consumer),
            str(bundle),
            str(runtime),
            str(prompt_path),
            str(case["max_new_tokens"]),
        ]
        record_evidence("commands", {"argv": command})
        native = _native(command)
    margin = case.get("logit_margin")
    native_ids, native_text = native["token_ids"], native["text"]
    with evidence_stage("reference"):
        reference_ids, reference_text, gaps = _reference(
            directory, prompt, case["max_new_tokens"], None if margin is None else native_ids
        )
    record_evidence("native", native)
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "reference_ids": reference_ids,
            "reference_text": reference_text,
        },
    )
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    if margin is None:
        record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
        checks = [
            ("Exact generated token IDs", "token_ids", native_ids == reference_ids),
            ("Exact decoded text", "text", native_text == reference_text),
        ]
    else:
        equal = sum(a == b for a, b in zip(native_ids, reference_ids, strict=False))
        minimum = case.get("min_equal_tokens", 0)
        print(
            f"Jais 2 logit margin: largest gap {max(gaps):.4g} (bound {margin}), "
            f"{equal}/{len(gaps)} tokens equal to the reference greedy tokens (minimum {minimum})"
        )
        record_evidence("thresholds", {"logit_margin": margin, "min_equal_tokens": minimum})
        record_evidence("logit_margin", {"gaps": gaps, "equal_tokens": equal})
        checks = [
            ("Every token within the logit margin", "logit_margin", max(gaps) <= margin),
            ("Enough tokens equal the reference", "equal_tokens", equal >= minimum),
            ("Visible native text", "native_text", bool(native_text.strip())),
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
        assert reference_text.strip(), "The reference completion must contain visible text"
        assert all(passed for _, _, passed in checks), [k for _, k, ok in checks if not ok]
