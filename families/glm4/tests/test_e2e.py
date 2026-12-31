# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native TextContinuation Task with the pinned BF16 Transformers model."""

from __future__ import annotations

import gc
import json
import math
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_FAMILY = "glm4"
_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "glm-z1-32b-0414.json").read_text(encoding="utf-8")
)
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}
# FP8 build of the same checkpoint: every generated token must be within the case's
# ``logit_gap_tolerance`` of the BF16 Transformers maximum (teacher-forced on the native
# tokens); exact parity with the BF16 reference is not required.
_FP8_MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "glm-z1-32b-0414-fp8.json").read_text(encoding="utf-8")
)
_FP8_CASES = {case["name"]: case for case in _FP8_MANIFEST["testcases"]}
_ALL_CASES = {**_CASES, **_FP8_CASES}
assert len(_ALL_CASES) == len(_CASES) + len(_FP8_CASES)
# Calibrated on GB300 (TRT 11.5.0.63, torch 2.12.0+cu130, transformers 5.2.0) on
# zai-org/GLM-Z1-32B-0414: n=9 healthy runs (4 fresh TRT builds, FP32-prob TRT,
# BF16 SDPA, BF16 eager, FP32 SDPA, and the #4098 nightly replay) had max_gap in
# [0.0, 0.125] (<= 1 BF16 ULP at logit ~19.25); n=10 defective runs (2x attention
# scale, broken RMSNorms, halved RoPE frequency, wrong tokens) had max_gap in
# [0.375, 22.81]. Two BF16 ULPs (0.25) separate healthy near-ties from defects.
# Applied only to glm-z1-32b-0414-english (0.0232-logit FP32 near-tie at step 3);
# glm-z1-32b-0414-chinese preserves exact greedy token-ID and text parity.
_NEAR_TIE_LOGIT_TOLERANCE = 0.25
_NEAR_TIE_CASES = frozenset({"glm-z1-32b-0414-english"})


def _name_set(values: list[str]) -> set[str]:
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def _is_e2e_item(item: object) -> bool:
    path = getattr(item, "path", None)
    if path is None:
        path = getattr(item, "fspath", None)
    if path is not None:
        return Path(str(path)).name == "test_e2e.py"
    name = getattr(item, "originalname", None)
    if not isinstance(name, str):
        raw_name = getattr(item, "name", None)
        name = raw_name.split("[", 1)[0] if isinstance(raw_name, str) else None
    return name is None or (name.startswith("test_") and name.endswith("e2e"))


def _require_selected(case_name: str, request: pytest.FixtureRequest) -> None:
    config = request.config
    models = _name_set(config.getoption("--e2e-model"))
    cases = _name_set(config.getoption("--e2e-testcase"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        lines = Path(models_file).read_text(encoding="utf-8").splitlines()
        models |= _name_set([line for line in lines if not line.lstrip().startswith("#")])
    if not models and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("set TRTMC_E2E=1 or select a GLM4 testcase")
    manifest = _FP8_MANIFEST if case_name in _FP8_CASES else _MANIFEST
    if models and models.isdisjoint((_FAMILY, manifest["name"])):
        pytest.skip(f"{_FAMILY} was not selected")
    if cases:
        collected = {
            item.callspec.params["case_name"]
            for item in request.session.items
            if _is_e2e_item(item)
            and hasattr(item, "callspec")
            and isinstance(item.callspec.params.get("case_name"), str)
        }
        if unknown := cases - collected:
            pytest.fail(f"No collected E2E testcase matches {sorted(unknown)}")
        if models and cases.isdisjoint(_ALL_CASES):
            pytest.fail(f"No GLM4 testcase matches {sorted(cases)}")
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


def _build_bundle(
    manifest: dict, tmp_path_factory: pytest.TempPathFactory, checkpoint: Path
) -> Path:
    bundle = tmp_path_factory.mktemp(_FAMILY) / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=_FAMILY,
            task="text_continuation",
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
        )
    )
    assert bundle.is_file() and bundle.stat().st_size > 0
    return bundle


@pytest.fixture(scope="module")
def _engine(tmp_path_factory: pytest.TempPathFactory, _checkpoint: Path) -> Path:
    return _build_bundle(_MANIFEST, tmp_path_factory, _checkpoint)


@pytest.fixture(scope="module")
def _fp8_engine(tmp_path_factory: pytest.TempPathFactory, _checkpoint: Path) -> Path:
    return _build_bundle(_FP8_MANIFEST, tmp_path_factory, _checkpoint)


def _run_native(bundle: Path, input_file: Path, max_new_tokens: int) -> dict:
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / "libtrtmc_model_glm4.so").is_file()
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


def _eos_token_ids(raw: object) -> set[int]:
    if type(raw) is int:
        return {raw}
    if isinstance(raw, (list, tuple, set)):
        return {token for token in raw if type(token) is int}
    return set()


def _teacher_forced_gaps(
    model, prompt_ids, native_ids: list[int], *, vocab_size: int | None = None
) -> list[float]:
    """Per native token: max BF16 reference logit over tokenizer vocab minus chosen logit."""
    import torch

    if not native_ids:
        return []
    limit = int(model.config.vocab_size) if vocab_size is None else vocab_size
    assert type(limit) is int and limit > 0, f"invalid vocab_size={limit!r}"
    assert all(type(token) is int and 0 <= token < limit for token in native_ids), (
        f"native token ID outside [0, {limit}): {native_ids}"
    )
    rows = []
    current = prompt_ids
    past = None
    for index, token in enumerate(native_ids):
        output = model(input_ids=current, past_key_values=past, use_cache=True)
        raw_logits = output.logits[0, -1]
        assert raw_logits.shape[-1] >= limit, (
            f"reference logits width {raw_logits.shape[-1]} < vocab_size {limit}"
        )
        logits = raw_logits[:limit].float()
        assert bool(torch.isfinite(logits).all()), f"reference produced non-finite logits at step {index}"
        rows.append(logits)
        past = output.past_key_values
        if index + 1 < len(native_ids):
            current = torch.tensor([[token]], dtype=torch.long, device=prompt_ids.device)
    stacked = torch.stack(rows, dim=0)
    chosen_ids = torch.tensor(native_ids, dtype=torch.long, device=prompt_ids.device)
    chosen = stacked.gather(1, chosen_ids[:, None])[:, 0]
    return (stacked.max(dim=-1).values - chosen).tolist()


def _valid_generation_ids(
    token_ids: list[int],
    *,
    max_new_tokens: int,
    eos_token_ids: set[int],
    vocab_size: int | None = None,
) -> bool:
    if not (0 < len(token_ids) <= max_new_tokens):
        return False
    if not all(
        type(token) is int and (token >= 0 if vocab_size is None else 0 <= token < vocab_size)
        for token in token_ids
    ):
        return False
    return (len(token_ids) == max_new_tokens or token_ids[-1] in eos_token_ids) and all(
        token not in eos_token_ids for token in token_ids[:-1]
    )


def _compare_greedy_continuation(
    *,
    native_ids: list[int],
    native_text: str,
    decoded_native_text: str,
    reference_ids: list[int],
    reference_text: str | None = None,
    teacher_forced_gaps: list[float],
    max_new_tokens: int,
    eos_token_ids: set[int],
    reference_eos_token_ids: set[int] | None = None,
    vocab_size: int | None = None,
    allow_near_tie: bool = False,
    tolerance: float = _NEAR_TIE_LOGIT_TOLERANCE,
) -> tuple[bool, list[dict[str, object]], str]:
    ref_eos = eos_token_ids if reference_eos_token_ids is None else reference_eos_token_ids
    reference_ok = _valid_generation_ids(
        reference_ids,
        max_new_tokens=max_new_tokens,
        eos_token_ids=ref_eos,
        vocab_size=vocab_size,
    )
    native_ok = _valid_generation_ids(
        native_ids,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_token_ids,
        vocab_size=vocab_size,
    )
    gaps_valid = (
        bool(native_ids)
        and len(teacher_forced_gaps) == len(native_ids)
        and all(
            isinstance(gap, (int, float))
            and not isinstance(gap, bool)
            and math.isfinite(gap)
            and gap >= 0.0
            for gap in teacher_forced_gaps
        )
    )
    text_ok = native_text == decoded_native_text
    exact_ids_ok = native_ids == reference_ids
    exact_text_ok = isinstance(reference_text, str) and native_text == reference_text
    checks: list[dict[str, object]] = []
    if not allow_near_tie:
        checks.extend(
            (
                {
                    "name": "exact_token_ids",
                    "label": "Native greedy token IDs match BF16 Transformers reference",
                    "scope": "independent_reference",
                    "actual": int(exact_ids_ok),
                    "operator": "==",
                    "expected": 1,
                    "passed": exact_ids_ok,
                },
                {
                    "name": "exact_reference_text",
                    "label": "Native decoded text matches BF16 Transformers reference",
                    "scope": "independent_reference",
                    "actual": int(exact_text_ok),
                    "operator": "==",
                    "expected": 1,
                    "passed": exact_text_ok,
                },
            )
        )
    if gaps_valid:
        max_gap = max(float(gap) for gap in teacher_forced_gaps)
        gap_ok = max_gap <= tolerance
        checks.append(
            {
                "name": "max_teacher_forced_logit_gap",
                "label": "Largest BF16 teacher-forced logit gap",
                "scope": "independent_reference",
                "actual": max_gap,
                "operator": "<=",
                "expected": tolerance,
                "passed": gap_ok,
            }
        )
    else:
        max_gap = None
        gap_ok = False
        checks.append(
            {
                "name": "teacher_forced_gaps_valid",
                "label": "Finite non-negative teacher-forced logit gaps",
                "scope": "contract",
                "actual": 0,
                "operator": "==",
                "expected": 1,
                "passed": False,
            }
        )
    checks.extend(
        (
            {
                "name": "decoded_text_exact",
                "label": "Native decoded text matches official tokenizer",
                "scope": "independent_reference",
                "actual": int(text_ok),
                "operator": "==",
                "expected": 1,
                "passed": text_ok,
            },
            {
                "name": "native_generation_valid",
                "label": "Native IDs are in vocabulary and reached max_new_tokens or EOS",
                "scope": "contract",
                "actual": int(native_ok),
                "operator": "==",
                "expected": 1,
                "passed": native_ok,
            },
            {
                "name": "reference_generation_valid",
                "label": "Reference IDs are in vocabulary and reached max_new_tokens or EOS",
                "scope": "contract",
                "actual": int(reference_ok),
                "operator": "==",
                "expected": 1,
                "passed": reference_ok,
            },
        )
    )
    exact_ok = True if allow_near_tie else (exact_ids_ok and exact_text_ok)
    passed = reference_ok and native_ok and gap_ok and text_ok and exact_ok
    if passed:
        return True, checks, ""
    reasons = []
    if not reference_ok:
        reasons.append(
            f"invalid reference generation {reference_ids!r} "
            f"(max_new_tokens={max_new_tokens}, vocab_size={vocab_size}, eos={sorted(ref_eos)})"
        )
    if not native_ok:
        reasons.append(
            f"invalid native generation {native_ids!r} "
            f"(max_new_tokens={max_new_tokens}, vocab_size={vocab_size}, eos={sorted(eos_token_ids)})"
        )
    if not allow_near_tie and not exact_ids_ok:
        reasons.append(f"native token IDs {native_ids} != reference {reference_ids}")
    if not allow_near_tie and not exact_text_ok:
        reasons.append(f"native text {native_text!r} != reference text {reference_text!r}")
    if not gaps_valid:
        reasons.append(f"invalid teacher_forced_gaps={teacher_forced_gaps!r}")
    elif not gap_ok:
        reasons.append(
            f"max teacher-forced BF16 logit gap {max_gap:.6g} > {tolerance} "
            f"(gaps={[round(float(gap), 6) for gap in teacher_forced_gaps]}, "
            f"native_ids={native_ids}, reference_ids={reference_ids})"
        )
    if not text_ok:
        reasons.append(f"native text {native_text!r} != tokenizer decode {decoded_native_text!r}")
    return False, checks, "; ".join(reasons)


def _run_reference(
    checkpoint: Path, input_file: Path, case: dict, native_ids: list[int]
) -> dict[str, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "selected GLM4 E2E requires CUDA"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    prompt = input_file.read_text(encoding="utf-8")
    tokens = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    prefix_length = tokens["input_ids"].shape[1]
    assert prefix_length >= case.get("min_prompt_tokens", 1)
    tokenizer_vocab_size = len(tokenizer)
    max_new_tokens = case["max_new_tokens"]
    native_in_budget = 0 < len(native_ids) <= max_new_tokens
    native_ids_valid = all(
        type(token) is int and 0 <= token < tokenizer_vocab_size for token in native_ids
    )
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
                max_new_tokens=max_new_tokens,
            )
            reference_ids = generated[0, prefix_length:].tolist()
            reference_ids_valid = all(
                type(token) is int and 0 <= token < tokenizer_vocab_size for token in reference_ids
            )
            gaps = (
                _teacher_forced_gaps(
                    model, tokens["input_ids"], native_ids, vocab_size=tokenizer_vocab_size
                )
                if native_in_budget and native_ids_valid
                else []
            )
        config_eos = _eos_token_ids(model.config.eos_token_id)
        gen_config = getattr(model, "generation_config", None)
        gen_eos = _eos_token_ids(getattr(gen_config, "eos_token_id", None))
        return {
            "reference_ids": reference_ids,
            "reference_text": (
                tokenizer.decode(reference_ids, skip_special_tokens=True)
                if reference_ids_valid
                else ""
            ),
            "decoded_native_text": (
                tokenizer.decode(native_ids, skip_special_tokens=True) if native_ids_valid else ""
            ),
            "teacher_forced_gaps": gaps,
            "eos_token_ids": config_eos,
            "reference_eos_token_ids": gen_eos or config_eos,
            "vocab_size": tokenizer_vocab_size,
        }
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.e2e
@pytest.mark.parametrize("case_name", list(_CASES))
def test_glm4_e2e(case_name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    _check_case(case_name, request, tmp_path)


@pytest.mark.e2e
@pytest.mark.parametrize("case_name", list(_FP8_CASES))
def test_glm4_fp8_e2e(case_name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    _check_case(case_name, request, tmp_path)


def _check_case(case_name: str, request: pytest.FixtureRequest, tmp_path: Path) -> None:
    _require_selected(case_name, request)
    quantized = case_name in _FP8_CASES
    manifest = _FP8_MANIFEST if quantized else _MANIFEST
    case = _ALL_CASES[case_name]
    input_file = tmp_path / "prompt.txt"
    input_file.write_text(case["prompt"], encoding="utf-8")
    record_evidence(
        "inputs",
        {
            "manifest": manifest,
            "case": case,
            "input_file": input_file,
            "prompt": input_file.read_text(encoding="utf-8"),
        },
    )

    with evidence_stage("build"):
        checkpoint = request.getfixturevalue("_checkpoint")
        bundle = request.getfixturevalue("_fp8_engine" if quantized else "_engine")
    with evidence_stage("native"):
        native = _run_native(bundle, input_file, case["max_new_tokens"])
        native_ids = native["token_ids"]
        native_text = native["text"]
        record_evidence("native", {"token_ids": native_ids, "text": native_text})
    with evidence_stage("reference"):
        reference = _run_reference(checkpoint, input_file, case, native_ids)
        reference_ids = reference["reference_ids"]
        reference_text = reference["reference_text"]
        decoded_native_text = reference["decoded_native_text"]
        teacher_forced_gaps = reference["teacher_forced_gaps"]
        eos_token_ids = reference["eos_token_ids"]
        reference_eos_token_ids = reference.get("reference_eos_token_ids", eos_token_ids)
        vocab_size = reference.get("vocab_size")
        record_evidence(
            "reference",
            {
                "reference_ids": reference_ids,
                "reference_text": reference_text,
                "decoded_native_text": decoded_native_text,
                "teacher_forced_gaps": [round(float(gap), 6) for gap in teacher_forced_gaps],
            },
        )
    with evidence_stage("compare"):
        allow_near_tie = quantized or case_name in _NEAR_TIE_CASES
        tolerance = case["logit_gap_tolerance"] if quantized else _NEAR_TIE_LOGIT_TOLERANCE
        rounded_gaps = [round(float(gap), 6) for gap in teacher_forced_gaps]
        record_evidence(
            "thresholds",
            {
                "allow_near_tie": allow_near_tie,
                "exact_parity_required": not allow_near_tie,
                "near_tie_logit_tolerance": tolerance,
            },
        )
        native_file = tmp_path / "native.json"
        decoded_native_file = tmp_path / "decoded_native.json"
        free_running_reference_file = tmp_path / "free_running_reference.json"
        native_file.write_text(
            json.dumps({"token_ids": native_ids, "text": native_text}, ensure_ascii=False),
            encoding="utf-8",
        )
        decoded_native_file.write_text(
            json.dumps({"token_ids": native_ids, "text": decoded_native_text}, ensure_ascii=False),
            encoding="utf-8",
        )
        free_running_reference_file.write_text(
            json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
            encoding="utf-8",
        )
        passed, checks, message = _compare_greedy_continuation(
            native_ids=native_ids,
            native_text=native_text,
            decoded_native_text=decoded_native_text,
            reference_ids=reference_ids,
            reference_text=reference_text,
            teacher_forced_gaps=teacher_forced_gaps,
            max_new_tokens=case["max_new_tokens"],
            eos_token_ids=eos_token_ids,
            reference_eos_token_ids=reference_eos_token_ids,
            vocab_size=vocab_size,
            allow_near_tie=allow_near_tie,
            tolerance=tolerance,
        )
        record_evidence(
            "reference_comparison",
            {
                "label": case_name,
                "scope": "independent_reference",
                "enforced": True,
                "native": native_file,
                "reference": free_running_reference_file,
                "decoded_native": decoded_native_file,
                "free_running_reference": free_running_reference_file,
                "native_token_ids": native_ids,
                "reference_token_ids": reference_ids,
                "teacher_forced_gaps": rounded_gaps,
                "checks": checks,
            },
        )
        assert passed, message
