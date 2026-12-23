# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native CLI and C/C++ SDK PLBART outputs with the pinned Transformers reference."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant


ROOT = Path(__file__).parent
FAMILY = "plbart"
MANIFESTS = {
    path.name: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}
# Case name -> (manifest file name, case).
CASES = {
    case["name"]: (source, case)
    for source, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
# Every manifest uses one checkpoint and one capacity; manifests differ in precision.
_SOURCES = {
    (manifest["hf_id"], manifest["hf_revision"], manifest["max_sequence_length"])
    for manifest in MANIFESTS.values()
}
assert len(_SOURCES) == 1, _SOURCES
((HF_ID, HF_REVISION, MAX_SEQUENCE_LENGTH),) = _SOURCES
NAMES = {manifest["name"] for manifest in MANIFESTS.values()}


def _variant(manifest) -> tuple[str, str]:
    return manifest["precision"], manifest.get("quantization") or "none"


def _selector_set(items) -> set[str]:
    return {name.strip() for item in items or () for name in str(item).split(",") if name.strip()}


def _selection(config) -> tuple[set[str], set[str]]:
    models = _selector_set(config.getoption("--e2e-model"))
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models.update(
            line.strip()
            for line in Path(model_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return models, _selector_set(config.getoption("--e2e-testcase"))


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = _selection(metafunc.config)
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(getattr(metafunc, "function", None), "trtmc_variant", None)
    own = {
        name
        for name, (source, _) in CASES.items()
        if variant is None or _variant(MANIFESTS[source]) == variant
    }
    if not models and not cases:
        metafunc.parametrize(
            "case_name",
            [
                pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selector required"))
                for name in CASES
                if name in own
            ],
        )
        return
    model_names = {FAMILY, *NAMES, *CASES}
    if models and not (models & model_names) and not any(n.startswith("plbart-") for n in models):
        metafunc.parametrize("case_name", [])
        return
    unknown = {n for n in (models | cases) - model_names if n.startswith("plbart-")}
    if unknown:
        raise pytest.UsageError(f"Unknown PLBART E2E selectors: {sorted(unknown)}")
    allowed = [
        name
        for name, (source, _) in CASES.items()
        if not models or models.intersection({FAMILY, MANIFESTS[source]["name"], name})
    ]
    selected = [name for name in allowed if not cases or name in cases]
    excluded = (cases & CASES.keys()) - set(allowed)
    if excluded or (not selected and (models & model_names)):
        raise pytest.UsageError("The E2E selectors did not select the requested PLBART cases")
    metafunc.parametrize("case_name", [name for name in selected if name in own])


def _required_path(name: str) -> Path:
    value = os.environ.get(name)
    assert value, f"selected PLBART E2E requires {name}"
    path = Path(value).resolve()
    assert path.exists(), f"selected PLBART E2E requires an existing {name}: {path}"
    return path


def _run_json(args, runtime: Path, stdin: str | None = None):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, (str(runtime), env.get("LD_LIBRARY_PATH", "")))
    )
    result = subprocess.run(
        [str(arg) for arg in args],
        input=stdin,
        text=True,
        capture_output=True,
        timeout=300,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    payloads = [line for line in result.stdout.splitlines() if line.startswith(("{", "["))]
    assert len(payloads) == 1, result.stdout[-4000:]
    return json.loads(payloads[0])


def _model_dir() -> tuple[Path, str]:
    explicit = os.environ.get("TRTMC_PLBART_MODEL_DIR")
    if explicit:
        return _required_path("TRTMC_PLBART_MODEL_DIR"), "unverified"
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=HF_ID,
            revision=HF_REVISION,
            local_files_only=True,
        )
    )
    assert snapshot.name == HF_REVISION
    return snapshot, HF_REVISION


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from families.plbart.config import Config
    from families.plbart.tokenizer import tokenizer_config

    directory, verified_revision = _model_dir()
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    binary = _required_path("TRTMC_BINARY")
    native_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert (runtime / "libtrtmc_model_plbart.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    assert torch.cuda.is_available(), "selected PLBART E2E requires a CUDA GPU"

    output = tmp_path_factory.mktemp("plbart")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    cfg = Config.from_directory(directory, MAX_SEQUENCE_LENGTH)
    tokenizer_path = output / "tokenizer.json"
    tokenizer_path.write_text(json.dumps(tokenizer_config(directory, cfg)), encoding="utf-8")

    parity_prompts = [
        *dict.fromkeys(case["prompt"] for _, case in CASES.values()),
        "def factorial(n): if n <= 1: return 1 else: return n * <mask>(n - 1)",
        "<s> hello <mask> world </s> __en_XX__",
        "__python__ def f(x): <mask>",
        "  multiple   spaces \t and\nnewlines  ",
        "Café résumé — fullwidth ＡＢＣ １２３",
        "don't can't won't it's I'm we're they've . ? ! , ' ",
        "emoji 🚀 test",
        "a\u00a0b\u200bc",
        "",
    ]
    decode_seqs = [tokenizer(prompt)["input_ids"] for prompt in parity_prompts]
    decode_seqs.append([0, 1, 2, 3, 50001, 50002, 50003, 50004])
    native_tok = _run_json(
        [native_dir / "test_plbart_tokenizer", tokenizer_path],
        runtime,
        json.dumps({"vocab": cfg.vocab_size, "prompts": parity_prompts, "tokens": decode_seqs}),
    )
    assert native_tok["ids"] == [tokenizer(prompt)["input_ids"] for prompt in parity_prompts]
    assert native_tok["text"] == [
        tokenizer.decode(seq, skip_special_tokens=True) for seq in decode_seqs
    ]

    bundles = {}

    def bundle_for(manifest) -> Path:
        """Build each manifest's bundle once per module."""
        if manifest["name"] not in bundles:
            bundle = output / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=directory,
                    output_path=bundle,
                    family=FAMILY,
                    task=manifest["task"],
                    backend="trt",
                    precision=manifest["precision"],
                    max_sequence_length=MAX_SEQUENCE_LENGTH,
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            bundles[manifest["name"]] = bundle
        return bundles[manifest["name"]]

    prior_matmul = torch.backends.cuda.matmul.allow_tf32
    prior_cudnn = torch.backends.cudnn.allow_tf32
    prior_precision = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        model, info = AutoModelForSeq2SeqLM.from_pretrained(
            directory, local_files_only=True, dtype=torch.float32, output_loading_info=True
        )
        assert not any(info[k] for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
        reference = model.cuda().eval()
        yield binary, native_dir, runtime, bundle_for, reference, tokenizer, verified_revision
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prior_matmul
        torch.backends.cudnn.allow_tf32 = prior_cudnn
        torch.set_float32_matmul_precision(prior_precision)


def _check_generation(tmp_path: Path, label: str, native: dict, reference: dict) -> None:
    native_path = tmp_path / f"{label}-native.json"
    reference_path = tmp_path / f"{label}-reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    native_ids = native["token_ids"]
    reference_ids = reference["token_ids"]
    token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        actual != expected for actual, expected in zip(native_ids, reference_ids)
    )
    text_mismatches = int(native["text"] != reference["text"])
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "token_mismatches",
                    "label": "Token mismatches",
                    "scope": "independent_reference",
                    "actual": token_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": token_mismatches == 0,
                },
                {
                    "name": "text_mismatches",
                    "label": "Text mismatches",
                    "scope": "independent_reference",
                    "actual": text_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": text_mismatches == 0,
                },
            ],
        },
    )
    assert native_ids == reference_ids
    assert native["text"] == reference["text"]


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_plbart_reference_e2e(case_name: str, request, tmp_path: Path) -> None:
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_plbart_fp16_reference_e2e(case_name: str, request, tmp_path: Path) -> None:
    _check_case(case_name, request, tmp_path)


def _check_case(case_name: str, request, tmp_path: Path) -> None:
    import torch

    binary, native_dir, runtime, bundle_for, reference, tokenizer, verified_revision = (
        request.getfixturevalue("checkpoint")
    )
    source_name, case = CASES[case_name]
    manifest = MANIFESTS[source_name]
    prompt = case["prompt"]
    count = int(case["max_new_tokens"])
    record_evidence("inputs", {"prompt": prompt, "max_new_tokens": count})
    record_evidence(
        "checkpoint",
        {
            "hf_id": HF_ID,
            "hf_revision": verified_revision,
            "precision": manifest["precision"],
        },
    )
    bundle = bundle_for(manifest)

    with evidence_stage("reference"), torch.inference_mode():
        source = tokenizer(prompt, return_tensors="pt").to("cuda")
        input_ids = source.input_ids[0].tolist()
        generated = reference.generate(**source, max_new_tokens=count, do_sample=False)[0]
        assert generated[0].item() == 0
        reference_ids = generated[1:].tolist()
        reference_text = tokenizer.decode(reference_ids, skip_special_tokens=True)
        assert reference_text.strip() and reference_ids[-1] == 2
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})

    with evidence_stage("native"):
        native = _run_json(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime,
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(count),
            ],
            runtime,
        )
    native_ids, native_text = native["token_ids"], native["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    _check_generation(
        tmp_path,
        "cli",
        {"token_ids": native_ids, "text": native_text},
        {"token_ids": reference_ids, "text": reference_text},
    )

    with evidence_stage("sdk"):
        sdk_c = _run_json(
            [native_dir / "test_plbart_sdk_c", bundle, runtime, prompt, str(count)],
            runtime,
        )
        assert sdk_c["task"] == "conditional_text_generation"
        _check_generation(
            tmp_path,
            "sdk-c",
            {"token_ids": sdk_c["token_ids"], "text": sdk_c["text"]},
            {"token_ids": reference_ids, "text": reference_text},
        )

        padded = [1, *input_ids, 1]
        sdk_cpp = _run_json(
            [native_dir / "test_plbart_sdk_cpp", bundle, runtime],
            runtime,
            json.dumps(
                [
                    {"text": prompt, "max_new_tokens": count},
                    {"tokens": padded, "max_new_tokens": count},
                    {"tokens": input_ids, "max_new_tokens": 1},
                ],
                ensure_ascii=False,
            ),
        )
        assert len(sdk_cpp) == 3
        with torch.inference_mode():
            padded_tensor = torch.tensor([padded], device="cuda")
            padded_ref = reference.generate(
                input_ids=padded_tensor,
                attention_mask=padded_tensor.ne(1),
                max_new_tokens=count,
                do_sample=False,
            )[0, 1:].tolist()
            forced_ref = reference.generate(**source, max_new_tokens=1, do_sample=False)[
                0, 1:
            ].tolist()
        assert forced_ref == [2]
        for label, actual, expected_ids in zip(
            ("sdk-cpp-text", "sdk-cpp-padded-ids", "sdk-cpp-forced-eos"),
            sdk_cpp,
            (reference_ids, padded_ref, forced_ref),
            strict=True,
        ):
            assert actual["task"] == "conditional_text_generation"
            _check_generation(
                tmp_path,
                label,
                {"token_ids": actual["token_ids"], "text": actual["text"]},
                {
                    "token_ids": expected_ids,
                    "text": tokenizer.decode(expected_ids, skip_special_tokens=True),
                },
            )
