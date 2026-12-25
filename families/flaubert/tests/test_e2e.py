# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the native FlauBERT vocabulary scores against the HF checkpoint."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from families.flaubert.tokenize import encode
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "flaubert"
# Every manifest pins the same checkpoint; they differ in build precision, quantization and
# tolerance. The fp32 manifest keeps the default bounds below.
MANIFESTS = {
    path.name: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
}
MANIFEST = MANIFESTS["flaubert-base-uncased.json"]
CASES = {
    item["name"]: item for manifest in MANIFESTS.values() for item in manifest["testcases"]
}
CASE_MANIFESTS = {
    item["name"]: manifest for manifest in MANIFESTS.values() for item in manifest["testcases"]
}
MANIFEST_NAMES = {manifest["name"] for manifest in MANIFESTS.values()}
MAX_ABSOLUTE_ERROR = 0.005


def _names(items):
    return {name.strip() for item in items for name in item.split(",") if name.strip()}


def _variant(manifest):
    return manifest["precision"], manifest.get("quantization") or "none"


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    owned = [name for name in CASES if variant in (None, _variant(CASE_MANIFESTS[name]))]
    config = metafunc.config
    models = _names(config.getoption("--e2e-model") or [])
    list_path = config.getoption("--e2e-models-file")
    if list_path:
        models |= _names(line for line in Path(list_path).read_text(encoding="utf-8").splitlines()
                         if not line.lstrip().startswith("#"))
    cases = _names(config.getoption("--e2e-testcase") or [])
    selected = [name for name in owned
                if (not models or models.intersection({FAMILY, CASE_MANIFESTS[name]["name"], name}))
                and (not cases or name in cases)]
    matched = [name for name in CASES
               if (not models or models.intersection({FAMILY, CASE_MANIFESTS[name]["name"], name}))
               and (not cases or name in cases)]
    if models.intersection({FAMILY, *MANIFEST_NAMES, *CASES}) and not matched:
        raise pytest.UsageError("FlauBERT E2E selector matched no cases")
    if not models and not cases:
        selected = [pytest.param(name, marks=pytest.mark.skip(reason="Explicit E2E selector required"))
                    for name in selected]
    if not selected and (cases or models):
        selected = [None]
    metafunc.parametrize("case_name", selected)


def _validate_selection(case_name, request):
    filters = _names(request.config.getoption("--e2e-testcase") or [])
    if filters and not request.config.getoption("--e2e-model") and not request.config.getoption(
        "--e2e-models-file"
    ):
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and (item.originalname or "").endswith("e2e")
        }
        if missing := filters - collected:
            pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name is None:
        pytest.skip("Selection belongs to another collected family")


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    assert all((item["hf_id"], item["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
               for item in MANIFESTS.values())
    checkpoint = Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    bundles = {}

    def bundle(manifest):
        if manifest["name"] not in bundles:
            path = tmp_path_factory.mktemp("flaubert") / manifest["bundle"]
            build(BuildRequest(
                model_dir=checkpoint,
                output_path=path,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            ))
            bundles[manifest["name"]] = path
        return bundles[manifest["name"]]

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    reference = AutoModelForMaskedLM.from_pretrained(checkpoint, local_files_only=True).eval()
    return checkpoint, bundle, tokenizer, reference


def _run_native(bundle, request_file, manifest):
    binary = os.environ["TRTMC_BINARY"]
    runtime_root = os.environ["TRTMC_RUNTIME_ROOT"]
    command = [binary, "encode", str(bundle), "--runtime-root", runtime_root,
               "--task", manifest["task"], "--token-ids", request_file.read_text(encoding="utf-8")]
    result = subprocess.run(command, text=True, capture_output=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _top_tokens(logits, tokenizer):
    return [tokenizer.decode(row.argmax().item()).strip() for row in logits]


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
def test_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16")
def test_fp16_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


def _check_case(case_name, request, tmp_path):
    import torch

    _validate_selection(case_name, request)
    checkpoint, bundles, tokenizer, reference = request.getfixturevalue("artifacts")
    manifest = CASE_MANIFESTS[case_name]
    bundle = bundles(manifest)
    max_error = float(manifest.get("max_absolute_error", MAX_ABSOLUTE_ERROR))
    min_agreement = float(manifest.get("min_top_token_agreement", 1.0))
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(CASES[case_name]["prompt"], encoding="utf-8")
    native_ids = encode(checkpoint, prompt_file)
    text = prompt_file.read_text(encoding="utf-8")
    reference_ids = tokenizer(text, add_special_tokens=True)["input_ids"]
    assert native_ids == reference_ids

    request_file = tmp_path / "token_ids.json"
    request_file.write_text(json.dumps(native_ids), encoding="utf-8")
    record_evidence("inputs", {"prompt": text, "prompt_file": prompt_file,
                               "token_ids": native_ids, "token_ids_file": request_file})
    payload = _run_native(bundle, request_file, manifest)
    positions = [index for index, token in enumerate(reference_ids)
                 if token == tokenizer.mask_token_id]
    assert positions
    assert payload["positions"]
    assert [row["token_index"] for row in payload["positions"]] == positions
    assert all(row["token_id"] == tokenizer.mask_token_id and row["input_index"] == 0
               for row in payload["positions"])
    assert payload["shape"] == [len(positions), reference.config.vocab_size]
    assert payload["axes"] == ["selected_position", "vocabulary_id"]
    native = np.asarray(payload["logits"], dtype=np.float32).reshape(payload["shape"])
    with torch.inference_mode():
        tokens = torch.tensor([reference_ids], dtype=torch.long)
        reference_logits = reference(input_ids=tokens).logits[0, positions].numpy()
    assert native.shape == reference_logits.shape
    assert np.isfinite(native).all() and np.isfinite(reference_logits).all()

    native_tokens = _top_tokens(native, tokenizer)
    reference_tokens = _top_tokens(reference_logits, tokenizer)
    native_path = tmp_path / "native_logits.npy"
    reference_path = tmp_path / "reference_logits.npy"
    np.save(native_path, native)
    np.save(reference_path, reference_logits)
    record_evidence("native", {"text": " | ".join(native_tokens), "logits": native_path})
    record_evidence("reference", {"reference_text": " | ".join(reference_tokens),
                                 "logits": reference_path})
    max_absolute_error = float(np.max(np.abs(native - reference_logits)))
    agreement = sum(a == b for a, b in zip(native_tokens, reference_tokens, strict=True))
    record_evidence("reference_comparison", {
        "label": f"{manifest['precision']} logits at all masks",
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            {"name": "max_absolute_error", "label": "Maximum absolute error",
             "scope": "independent_reference", "actual": max_absolute_error, "operator": "<=",
             "expected": max_error, "passed": max_absolute_error <= max_error},
            {"name": "top_token_agreement", "label": "Masks with identical top token",
             "scope": "independent_reference", "actual": agreement, "operator": ">=",
             "expected": min_agreement * len(positions),
             "passed": agreement >= min_agreement * len(positions)},
        ],
    })
    assert max_absolute_error <= max_error
    assert agreement >= min_agreement * len(positions), (native_tokens, reference_tokens)
    print(f"{case_name}: {native_tokens}, max absolute error {max_absolute_error:.6g}")
