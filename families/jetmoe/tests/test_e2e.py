# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline greedy continuation against the pinned Transformers JetMoE checkpoint."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests" / "jetmoe-8b.json").read_text(encoding="utf-8"))
CASES = {case["name"]: (MANIFEST, case) for case in MANIFEST["testcases"]}


def _require_selected(case_name, manifest, request):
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
        pytest.skip("JetMoE E2E has no explicit selection")
    family_matches = {
        name
        for name, (m, _) in CASES.items()
        if not model_filters or bool(model_filters & {m["family"], m["name"], name})
    }
    if model_filters and not family_matches:
        pytest.skip(f"{case_name} was not selected")
    if model_filters and not (model_filters & {manifest["family"], manifest["name"], case_name}):
        pytest.skip(f"{case_name} was not selected")
    if testcase_filters:
        collected = {
            str(params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        if model_filters and not (testcase_filters & family_matches):
            pytest.fail(
                f"Requested testcase does not match any selected JetMoE E2E case: {testcase_filters}"
            )
        if not model_filters and not (testcase_filters & collected):
            pytest.fail(
                f"Requested testcase does not match any selected E2E case: {testcase_filters}"
            )
        if case_name not in testcase_filters:
            pytest.skip(f"{case_name} was not selected")


def _assert_tokenizer_parity(executable, tokenizer_path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prompts = [
        "",
        " Leading space",
        "Hello<s>there",
        "<s>foo</s>bar",
        "Café — 北海道",
        "𠮷🚀",
        "a\x00b",
        "a\tb\nc",
        "▁hello",
        "   ",
    ]
    encoded = [tokenizer.encode(prompt).ids for prompt in prompts]
    vocab_size = tokenizer.get_vocab_size()
    byte_ids = [
        [tokenizer.token_to_id(piece) for piece in pieces]
        for pieces in (
            ("<0xFF>", "<0x41>"),
            ("<0xC3>", "<0xA9>"),
            ("<0x20>",),
        )
    ]
    ids = encoded + [[token] for token in range(vocab_size)] + byte_ids
    rejection_requests = [{"invalid_utf8": True}, {"invalid_utf8": False}]
    completed = subprocess.run(
        [str(executable), str(tokenizer_path)],
        input=json.dumps(prompts + ids + rejection_requests, ensure_ascii=False),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    expected = (
        encoded
        + [tokenizer.decode(seq) for seq in ids]
        + [
            "JetMoE text must be valid UTF-8",
            "JetMoE prefix exceeds the token budget",
        ]
    )
    assert json.loads(completed.stdout) == expected


def _reference(directory, prompt_path, max_new_tokens, *, device="cuda"):
    import torch
    from tokenizers import Tokenizer
    from transformers import JetMoeConfig, JetMoeForCausalLM

    raw = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    # The original release predates Transformers' config field names.
    for old, new in (
        ("ffn_hidden_size", "intermediate_size"),
        ("n_positions", "max_position_embeddings"),
        ("moe_num_experts", "num_local_experts"),
        ("moe_top_k", "num_experts_per_tok"),
    ):
        raw[new] = raw.pop(old)
    raw.pop("num_attention_heads")
    cfg = JetMoeConfig(**raw)
    model, diagnostics = JetMoeForCausalLM.from_pretrained(
        directory,
        config=cfg,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
        output_loading_info=True,
    )
    assert not diagnostics["missing_keys"], diagnostics
    assert not diagnostics["unexpected_keys"], diagnostics
    assert not diagnostics["mismatched_keys"], diagnostics
    model = model.to(device).eval()
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    ids = tokenizer.encode(prompt_path.read_bytes().decode("utf-8")).ids
    inputs = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        tokens = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=cfg.eos_token_id,
        )[0, len(ids) :].tolist()
    return tokens, tokenizer.decode(tokens, skip_special_tokens=True)


@pytest.mark.parametrize("case_name", CASES)
def test_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    _require_selected(case_name, manifest, request)

    from huggingface_hub import snapshot_download

    from tensorrt_model_connect import BuildRequest, build

    assert MANIFEST["trust_remote_code"] is False
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    executable = build_dir / "test_jetmoe_sdk_cpp"
    assert executable.is_file(), f"Build the JetMoE C++ SDK consumer: {executable}"
    fixture = ROOT / "data" / case["input_fixture"]
    prompt = tmp_path / fixture.name
    prompt.write_bytes(fixture.read_bytes().removesuffix(b"\n"))
    maximum = case["max_new_tokens"]
    record_evidence(
        "inputs",
        {
            "prompt": prompt.read_bytes().decode("utf-8"),
            "prompt_file": prompt,
            "max_new_tokens": maximum,
        },
    )
    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})
    with evidence_stage("checkpoint"):
        directory = Path(
            snapshot_download(
                repo_id=MANIFEST["hf_id"],
                revision=MANIFEST["hf_revision"],
                allow_patterns=["*.json", "*.safetensors"],
                local_files_only=True,
            )
        )
    with evidence_stage("tokenizer"):
        _assert_tokenizer_parity(
            build_dir / "test_jetmoe_tokenizer_check", directory / "tokenizer.json"
        )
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
    with evidence_stage("native"):
        completed = subprocess.run(
            [str(executable), str(bundle), str(runtime), str(prompt), str(maximum)],
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        native = json.loads(completed.stdout)
    with evidence_stage("reference"):
        import torch

        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            reference_ids, reference_text = _reference(directory, prompt, maximum)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    native_ids, native_text = native["token_ids"], native["text"]
    native_answer = native_text.partition("\n")[0].strip().casefold().removesuffix(".")
    reference_answer = reference_text.partition("\n")[0].strip().casefold().removesuffix(".")
    record_evidence("native", {"token_ids": native_ids, "text": native_text})
    record_evidence("reference", {"reference_ids": reference_ids, "reference_text": reference_text})
    native_output = tmp_path / "native.json"
    reference_output = tmp_path / "reference.json"
    native_output.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_output.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy text continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_output,
            "reference": reference_output,
            "checks": [
                {
                    "name": name,
                    "scope": scope,
                    "actual": int(passed),
                    "operator": "==",
                    "expected": 1,
                    "passed": passed,
                }
                for name, scope, passed in (
                    ("token_ids", "independent_reference", native_ids == reference_ids),
                    ("text", "independent_reference", native_text == reference_text),
                    ("native_answer", "contract", native_answer == "paris"),
                    ("reference_answer", "contract", reference_answer == "paris"),
                )
            ],
        },
    )
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert native_answer == "paris"
    assert reference_answer == "paris"
