# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned local checkpoint to the native public Task CLI, with a PyTorch oracle."""

import json
import os
import re
import struct
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

from families.mpt.tests.engine import engine_logits
from families.mpt.tests.reference import checkpoint, greedy, load_reference, logit_control


_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/mpt-tiny-random-fp32.json").read_text(encoding="utf-8")
)
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _values(config, option):
    return {
        value.strip()
        for group in config.getoption(option)
        for value in group.split(",")
        if value.strip()
    }


def _select(request, case_name):
    models = _values(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _values(request.config, "--e2e-testcase")
    eligible = set(_CASES)
    if models and not models.intersection({"mpt", _MANIFEST["name"]}):
        eligible &= models
        if not eligible:
            pytest.skip("MPT testcase is outside the requested model selection")
    if cases and not cases.intersection(eligible):
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        }
        if models or not cases.intersection(collected):
            pytest.fail(f"No selected MPT E2E testcase matches {sorted(cases)}")
    if case_name not in eligible or (cases and case_name not in cases):
        pytest.skip("MPT testcase is outside the requested case selection")
    if not (cases or models or os.getenv("TRTMC_E2E") == "1"):
        pytest.skip("Select a real MPT E2E testcase to exercise TensorRT")


@pytest.fixture(scope="session")
def _artifacts(tmp_path_factory):
    from tokenizers import Tokenizer

    directory = checkpoint(_MANIFEST["hf_id"], _MANIFEST["hf_revision"])
    bundle = tmp_path_factory.mktemp("mpt") / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=directory,
            output_path=bundle,
            family="mpt",
            task="text_continuation",
            precision=_MANIFEST["precision"],
            max_sequence_length=_MANIFEST["max_sequence_length"],
            tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
        )
    )
    return (
        directory,
        bundle,
        Tokenizer.from_file(str(directory / "tokenizer.json")),
        load_reference(directory),
    )


def _probe(directory, prompts):
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--target", "mpt_tokenizer_probe"],
        check=True,
        timeout=180,
    )
    probe = build_dir / "families" / "mpt" / "mpt_tokenizer_probe"
    completed = subprocess.run(
        [str(probe), str(directory / "tokenizer.json")],
        input=json.dumps(prompts),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    rejected = subprocess.run(
        [str(probe), str(directory / "tokenizer.json"), "--raw"],
        input=b"invalid \xc0\xaf suffix",
        capture_output=True,
        timeout=30,
    )
    assert rejected.returncode == 1
    assert b"valid UTF-8" in rejected.stderr
    oversized = subprocess.run(
        [str(probe), str(directory / "tokenizer.json"), "--raw"],
        input=b"a" * (3 * 1024 * 1024),
        capture_output=True,
        timeout=30,
    )
    assert oversized.returncode == 1
    assert b"raw prefix cannot fit the token budget" in oversized.stderr
    return json.loads(completed.stdout)


def _native_logits(bundle, prompt_ids):
    with bundle.open("rb") as stream:
        assert stream.read(8) == b"BUNDLE\x01\x00"
        size = struct.unpack("<Q", stream.read(8))[0]
        entry = json.loads(stream.read(size))["sections"]["engine.plan"]
        stream.seek(16 + size + entry["offset"])
        plan = stream.read(entry["length"])
    return engine_logits(plan, prompt_ids)


def _check_continuation_defaults(directory, main_bundle, prompt, prompt_ids, model, tmp_path):
    context = 16
    bundle = tmp_path / "short-context.bundle"
    build(
        BuildRequest(
            model_dir=directory,
            output_path=bundle,
            family="mpt",
            task="text_continuation",
            precision="fp32",
            max_sequence_length=context,
        )
    )
    command = [
        os.environ["TRTMC_BINARY"],
        "run",
        str(bundle),
        "--runtime-root",
        os.environ["TRTMC_RUNTIME_ROOT"],
        "--prompt",
        prompt,
    ]
    count = context - len(prompt_ids)
    assert 0 < count < 32
    automatic = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert automatic.returncode == 0, automatic.stderr
    reference_ids = greedy(model, prompt_ids, count)
    assert len(reference_ids) == count
    assert json.loads(automatic.stdout)["token_ids"] == reference_ids

    main_command = command.copy()
    main_command[2] = str(main_bundle)
    main_default = subprocess.run(main_command, capture_output=True, text=True, timeout=180)
    assert main_default.returncode == 0, main_default.stderr
    main_reference = greedy(model, prompt_ids, 32)
    assert len(main_reference) == 32
    assert json.loads(main_default.stdout)["token_ids"] == main_reference

    zero = subprocess.run(
        [*command, "--max-new-tokens", "0"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert zero.returncode == 0, zero.stderr
    assert json.loads(zero.stdout)["token_ids"] == []

    overflow = subprocess.run(
        [*command, "--max-new-tokens", str(count + 1)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert overflow.returncode != 0
    assert f"MPT prompt has more than {len(prompt_ids) - 1} tokens" in overflow.stderr


@pytest.mark.trt
@pytest.mark.parametrize("case_name", _CASES)
def test_e2e(case_name, request, tmp_path):
    _select(request, case_name)
    import torch

    directory, bundle, tokenizer, model = request.getfixturevalue("_artifacts")
    case = _CASES[case_name]
    source = tmp_path / "prompt.txt"
    source.write_text(case["prompt"], encoding="utf-8")
    prompt = source.read_text(encoding="utf-8")
    count = case["max_new_tokens"]

    prompt_ids = tokenizer.encode(prompt).ids
    probes = [
        prompt,
        "<|endoftext|>\u0338end",
        " " * 28 + "done",
        "before\U00040000after",
        "DON'T don't I'LL I'll",
        "1\U00010d402 3\U00016d704 5\U0001ccf06 a\U000105c0b",
        "\u09fe\u06e3",
        "x\u1df6\u0316",
        "\U00011935\U00011930",
        "\U00016d63\U00016d67",
    ]
    for text, native in zip(probes, _probe(directory, probes), strict=True):
        ids = tokenizer.encode(text).ids
        assert native["ids"] == ids
        assert native["text"] == tokenizer.decode(ids)
    record_evidence("inputs", {"prompt": prompt, "file": source, "token_ids": prompt_ids})
    command = [
        os.environ["TRTMC_BINARY"],
        "run",
        str(bundle),
        "--runtime-root",
        os.environ["TRTMC_RUNTIME_ROOT"],
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(count),
    ]
    record_evidence("commands", {"argv": command})
    completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    native_ids = payload["token_ids"]
    native_text = payload["text"]
    reference_ids = greedy(model, prompt_ids, count)
    reference_text = tokenizer.decode(reference_ids)
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    assert native_ids == reference_ids
    assert native_text == reference_text
    if case_name == "mpt-tiny-random-english":
        _check_continuation_defaults(directory, bundle, prompt, prompt_ids, model, tmp_path)

    # Token agreement alone is weak for random tied embeddings, which can
    # repeatedly select the last prompt token. Compare the whole logits row.
    reference_logits, wrong_logits = logit_control(model, prompt_ids)
    native_logits = _native_logits(bundle, prompt_ids)
    assert native_logits.shape == (1, model.config.vocab_size)
    # Across the two pinned prompts, the B300 baseline max error was 4.1e-6.
    # Reversing ALiBi heads changed the CPU oracle by at least 0.92 on each prompt.
    atol = rtol = 2e-4
    torch.testing.assert_close(native_logits, reference_logits, atol=atol, rtol=rtol)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(wrong_logits, reference_logits, atol=atol, rtol=rtol)
    record_evidence(
        "numerics",
        {
            "max_abs_logit_error": (native_logits - reference_logits).abs().max().item(),
            "wrong_head_order_max_abs_error": (wrong_logits - reference_logits).abs().max().item(),
        },
    )

    native_output = tmp_path / "native.json"
    reference_output = tmp_path / "reference.json"
    native_output.write_text(json.dumps({"text": native_text, "ids": native_ids}))
    reference_output.write_text(json.dumps({"text": reference_text, "ids": reference_ids}))
    error = (native_logits - reference_logits).abs()
    max_error_ratio = (error / (atol + rtol * reference_logits.abs())).max().item()
    recorded_checks = [
        ("token_mismatch", "Token sequence mismatch", int(native_ids != reference_ids), "==", 0),
        ("text_mismatch", "Decoded text mismatch", int(native_text != reference_text), "==", 0),
        (
            "logit_error_ratio",
            "Largest logit error relative to tolerance",
            max_error_ratio,
            "<=",
            1.0,
        ),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Stock Transformers continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_output,
            "reference": reference_output,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": actual,
                    "operator": op,
                    "expected": expected,
                    "passed": (actual == expected if op == "==" else actual <= expected),
                }
                for name, label, actual, op, expected in recorded_checks
            ],
        },
    )
