# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from families.nystromformer.tokenizer import export_tokenizer

FAMILY = "nystromformer"
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
# Every manifest uses the same checkpoint snapshot and task.
(MANIFEST,) = {(m["hf_id"], m["hf_revision"], m["task"]): m for m in MANIFESTS.values()}.values()
TASKS = frozenset({MANIFEST["task"]})
# FP32 bound; an fp16 case states its own.
DEFAULT_MAX_ABS = 0.005


def _filters(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in str(value).split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _filters(config, "--e2e-model")
    cases = _filters(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    family_named = bool(models & ({FAMILY} | MANIFESTS.keys()))
    selected = [
        case
        for case, (manifest, _) in CASES.items()
        if (not models or bool(models & {FAMILY, manifest["name"], case}))
        and (not cases or case in cases)
    ]
    if not models and not cases:
        selected = [
            pytest.param(case, marks=pytest.mark.skip(reason="select an E2E case explicitly"))
            for case in selected
        ]
    elif not selected and (
        family_named or bool(models & CASES.keys()) or bool(cases & CASES.keys())
    ):
        raise pytest.UsageError("Nyströmformer filters do not select a common case")
    elif not selected and cases and not models:
        selected = [pytest.param(None, id="unmatched-nystromformer-selection")]
    metafunc.parametrize("case_name", selected)


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    built = {}

    def get(manifest):
        if manifest["name"] not in built:
            output = tmp_path_factory.mktemp(FAMILY) / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=output,
                        family=FAMILY,
                        task=manifest["task"],
                        precision=manifest["precision"],
                        quantization=manifest.get("quantization"),
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[manifest["name"]] = output
        return built[manifest["name"]]

    return get


@pytest.fixture(scope="module")
def reference(checkpoint):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(
        checkpoint,
        use_safetensors=False,
        local_files_only=True,
        dtype="float32",
    ).eval()
    return tokenizer, model


def _required_path(key):
    value = os.environ.get(key)
    assert value, f"selected {FAMILY} E2E requires {key}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E path does not exist: {path}"
    return path


def _run_json(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    objects = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(objects) == 1, result.stdout[-1000:]
    return objects[0]


def _native(bundle, input_file, prompt):
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    build_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")
    payload = _run_json(
        [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--task",
            MANIFEST["task"],
            "--text",
            prompt,
        ]
    )
    sdk_ids = {}
    for language in ("c", "cpp"):
        consumer = build_dir / f"test_nystromformer_sdk_{language}"
        sdk = _run_json([str(consumer), str(bundle), str(runtime), str(input_file)])
        sdk_ids[language] = sdk["best_ids"]
    return payload, sdk_ids


@pytest.fixture(scope="module")
def tokenizer_parity(checkpoint, reference, tmp_path_factory):
    tokenizer, _ = reference
    cases = [
        "   [MASK]  abc ",
        "  hi ",
        "CAFÉ\t has [MASK] nearby.",
        "a▁b",
        "a🔵🔴b",
        "a[MASK]b",
        "A '' `` test",
        "ﬁancé",
        "<pad>hello[SEP]",
        "",
        *(case["prompt"] for _, case in CASES.values()),
    ]
    serialized = tmp_path_factory.mktemp(FAMILY + "-tokenizer") / "tokenizer.json"
    serialized.write_text(
        json.dumps(export_tokenizer(checkpoint, len(tokenizer))), encoding="utf-8"
    )
    probe = _required_path("TRTMC_NATIVE_BUILD_DIR") / "test_nystromformer_tokenizer"
    result = subprocess.run(
        [str(probe), str(serialized)],
        input=json.dumps(cases),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout), tokenizer(cases)["input_ids"]


def _predictions(tokenizer, rows):
    ids = rows.argmax(axis=1).tolist()
    words = [tokenizer.decode([item], skip_special_tokens=False) for item in ids]
    return ids, words


def test_official_checkpoint_e2e(case_name, request, tmp_path):
    import numpy as np
    import torch

    if case_name is None:
        wanted = _filters(request.config, "--e2e-testcase")
        for item in request.session.items:
            callspec = getattr(item, "callspec", None)
            if callspec is not None and callspec.params.get("case_name") in wanted:
                pytest.skip("this selection belongs to another collected family")
        pytest.fail(f"no collected E2E case matches {sorted(wanted)}", pytrace=False)

    manifest, case = CASES[case_name]
    max_abs = case.get("max_abs", DEFAULT_MAX_ABS)
    # Top-token mismatches against the FP32 reference allowed for a quantized build.
    max_mismatches = case.get("max_top1_mismatches", 0)
    min_cosine = case.get("min_cosine", -1.0)
    input_file = tmp_path / "input.txt"
    input_file.write_text(case["prompt"], encoding="utf-8")
    prompt = input_file.read_text(encoding="utf-8")
    record_evidence("inputs", {"prompt": prompt, "input_file": input_file})
    record_evidence(
        "checkpoint",
        {
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
        },
    )
    native_tokenization, reference_tokenization = request.getfixturevalue("tokenizer_parity")
    record_evidence(
        "tokenizer_comparison",
        {
            "native_input_ids": native_tokenization,
            "reference_input_ids": reference_tokenization,
        },
    )
    bundle = request.getfixturevalue("bundles")(manifest)
    tokenizer, model = request.getfixturevalue("reference")
    with evidence_stage("native"):
        payload, sdk_ids = _native(bundle, input_file, prompt)
    with evidence_stage("reference"), torch.inference_mode():
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded.input_ids[0]
        masked = (input_ids == tokenizer.mask_token_id).nonzero().flatten()
        selected = masked if masked.numel() else torch.arange(input_ids.numel())
        reference_logits = model(**encoded).logits[0, selected].numpy()
    assert payload["task"] == MANIFEST["task"]
    assert payload["score_kind"] == "logit"
    assert payload["vocabulary_id"] == FAMILY
    assert payload["axes"] == ["selected_position", "vocabulary_id"]
    assert payload["shape"] == list(reference_logits.shape)
    assert [item["token_index"] for item in payload["positions"]] == selected.tolist()
    assert [item["token_id"] for item in payload["positions"]] == input_ids[selected].tolist()
    native_logits = np.array(payload["logits"], dtype=np.float32).reshape(reference_logits.shape)
    assert np.isfinite(native_logits).all()
    assert np.isfinite(reference_logits).all()
    native_ids, native_words = _predictions(tokenizer, native_logits)
    reference_ids, reference_words = _predictions(tokenizer, reference_logits)
    if not masked.numel():
        pieces = tokenizer.convert_ids_to_tokens(input_ids.tolist())
        native_words = [
            f"{piece} → {word}" for piece, word in zip(pieces, native_words, strict=True)
        ]
        reference_words = [
            f"{piece} → {word}" for piece, word in zip(pieces, reference_words, strict=True)
        ]
    record_evidence("native", {"text": ", ".join(native_words), "token_ids": native_ids})
    record_evidence(
        "reference",
        {
            "reference_text": ", ".join(reference_words),
            "reference_ids": reference_ids,
        },
    )
    record_evidence(
        "thresholds",
        {
            "max_abs_logit_error": max_abs,
            "max_top1_mismatches": max_mismatches,
            "min_cosine": min_cosine,
        },
    )
    max_error = float(np.max(np.abs(native_logits - reference_logits)))
    cosine = float(
        np.min(
            (native_logits * reference_logits).sum(axis=1)
            / np.linalg.norm(native_logits, axis=1)
            / np.linalg.norm(reference_logits, axis=1)
        )
    )
    mismatches = sum(a != b for a, b in zip(native_ids, reference_ids, strict=True))
    native_path = tmp_path / "native-logits.npy"
    reference_path = tmp_path / "reference-logits.npy"
    np.save(native_path, native_logits)
    np.save(reference_path, reference_logits)
    record_evidence(
        "reference_comparison",
        {
            "label": "Vocabulary logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "max_abs_logit_error",
                    "label": "Maximum absolute logit error",
                    "scope": "independent_reference",
                    "actual": max_error,
                    "operator": "<=",
                    "expected": max_abs,
                    "passed": max_error <= max_abs,
                },
                {
                    "name": "min_cosine",
                    "label": "Lowest per-row logit cosine",
                    "scope": "independent_reference",
                    "actual": cosine,
                    "operator": ">=",
                    "expected": min_cosine,
                    "passed": cosine >= min_cosine,
                },
                {
                    "name": "tokenizer_ids",
                    "label": "Tokenizer input-sequence mismatches",
                    "scope": "independent_reference",
                    "actual": max(len(native_tokenization), len(reference_tokenization))
                    - sum(
                        actual == expected
                        for actual, expected in zip(native_tokenization, reference_tokenization)
                    ),
                    "operator": "==",
                    "expected": 0,
                    "passed": native_tokenization == reference_tokenization,
                },
            ]
            + [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": max(len(ids), len(reference_ids))
                    - sum(actual == expected for actual, expected in zip(ids, reference_ids)),
                    "operator": "<=",
                    "expected": max_mismatches,
                    "passed": len(ids) == len(reference_ids)
                    and sum(a != b for a, b in zip(ids, reference_ids)) <= max_mismatches,
                }
                for name, label, ids in (
                    ("cli_argmax", "CLI top token mismatches", native_ids),
                    ("c_argmax", "C SDK top token mismatches", sdk_ids["c"]),
                    ("cpp_argmax", "C++ SDK top token mismatches", sdk_ids["cpp"]),
                )
            ],
        },
    )
    assert native_tokenization == reference_tokenization
    assert mismatches <= max_mismatches, (native_words, reference_words)
    assert sdk_ids == {"c": native_ids, "cpp": native_ids}
    # FP32: across the four prompts on one FP32 GB300/TensorRT 11.4 run, the
    # largest absolute error was 2.29e-5. CPU negative controls were at least
    # 0.358 with shifted positions and 0.937 with a padded masked request.
    # fp16 and FP8 cases carry their own bounds in the manifest.
    assert max_error <= max_abs
    assert cosine >= min_cosine
