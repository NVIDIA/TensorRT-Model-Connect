# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare both public feature tasks to the pinned Transformers CANINE-C checkpoint."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "canine"
MANIFEST_PATHS = sorted((Path(__file__).parent / "manifests").glob("*.json"))
MANIFESTS = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in MANIFEST_PATHS}
# Case name -> (manifest file name, case).
CASES = {
    case["name"]: (source, case)
    for source, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
# NVIDIA B300, TensorRT 11.4.0.106: 266 character rows and two pooler vectors of the
# fp32 engine had maximum error 5.08e-6. Swapping token order or substituting the
# final character CLS for the pooler gave errors of at least 0.809. A case may set
# its own bound (``max_relative_l2``).
_RELATIVE_L2 = 0.0004
TOKEN_TASK = "text_to_token_features"
POOL_TASK = "text_to_pooled_features"


def _selectors(values):
    return {name.strip() for value in values or [] for name in value.split(",") if name.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _selectors(config.getoption("--e2e-model"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _selectors(config.getoption("--e2e-testcase"))
    names = {manifest["name"] for manifest in MANIFESTS.values()}
    owned = {FAMILY, *names, *CASES}
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    matched = [
        name
        for name, (source, _) in CASES.items()
        if (variant is None or _variant(MANIFESTS[source]) == variant)
        and (not models or name in models or {FAMILY, MANIFESTS[source]["name"]} & models)
        and (not cases or name in cases)
    ]
    if not matched and models & owned and variant is None:
        raise pytest.UsageError("The explicit CANINE model and testcase selection matched no cases")
    enabled = models or cases
    params = matched if enabled else []
    # Keep one marked case available to check unmatched testcase-only requests at runtime.
    metafunc.parametrize("case_name", params or [None])


def _variant(manifest):
    return manifest["precision"], manifest.get("quantization") or "none"


def _required_path(variable):
    value = os.environ.get(variable)
    assert value, f"selected CANINE E2E requires {variable}"
    path = Path(value).resolve()
    assert path.exists(), f"selected CANINE E2E cannot find {variable}: {path}"
    return path


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="module")
def checkpoint():
    return _checkpoint(next(iter(MANIFESTS.values())))


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """One bundle per manifest, built on first use."""
    built = {}

    def bundle(source):
        if source not in built:
            manifest = MANIFESTS[source]
            path = tmp_path_factory.mktemp("canine_bundle") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        _checkpoint(manifest),
                        path,
                        FAMILY,
                        manifest["task"],
                        manifest["precision"],
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                        quantization=manifest.get("quantization"),
                    )
                )
            built[source] = path
        return built[source]

    return bundle


def _native_features(bundle_path, task, *source):
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    result = subprocess.run(
        [
            str(binary),
            "encode",
            str(bundle_path),
            "--runtime-root",
            str(runtime_root),
            "--task",
            task,
            *source,
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=120,
    )
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def reference(checkpoint):
    from transformers import CanineModel, CanineTokenizer

    return (
        CanineTokenizer.from_pretrained(checkpoint, local_files_only=True),
        CanineModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True).eval(),
    )


def _compare(tmp_path, name, actual, expected, limit):
    assert actual.shape == expected.shape and actual.size
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    actual_rows = np.atleast_2d(actual).astype(np.float64)
    expected_rows = np.atleast_2d(expected).astype(np.float64)
    reference_norms = np.linalg.norm(expected_rows, axis=1)
    assert np.all(reference_norms > 0)
    error = float(np.max(np.linalg.norm(actual_rows - expected_rows, axis=1) / reference_norms))
    print(f"CANINE {name}: max_row_relative_l2={error:.6g} (bound {limit})")
    native_file = tmp_path / f"{name}_native.npy"
    reference_file = tmp_path / f"{name}_reference.npy"
    np.save(native_file, actual)
    np.save(reference_file, expected)
    record_evidence(
        "reference_comparison",
        {
            "label": name,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": "max_row_relative_l2",
                    "label": "Maximum relative L2 across feature rows",
                    "scope": "independent_reference",
                    "actual": error,
                    "operator": "<=",
                    "expected": limit,
                    "passed": error <= limit,
                }
            ],
        },
    )
    assert error <= limit, f"{name} maximum relative L2={error}"


def _known_testcases(items):
    known = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        if name.startswith("test_") and name.endswith("e2e") and hasattr(item, "callspec"):
            case = item.callspec.params.get("case_name")
            if isinstance(case, str) and case:
                known.add(case)
    return known


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


def _check_case(case_name, request, tmp_path):
    if case_name is None:
        selected = _selectors(request.config.getoption("--e2e-testcase"))
        if (
            selected
            and not _selectors(request.config.getoption("--e2e-model"))
            and not request.config.getoption("--e2e-models-file")
        ):
            known = _known_testcases(request.session.items)
            assert selected <= known, f"Unknown E2E testcase(s): {sorted(selected - known)}"
        pytest.skip("CANINE E2E requires explicit selection")

    import torch

    assert torch.cuda.is_available(), "selected CANINE E2E requires one CUDA GPU"
    source, case = CASES[case_name]
    manifest = MANIFESTS[source]
    prompt = case["prompt"]
    record_evidence("inputs", {"prompt": prompt, "source": source})
    tokenizer, model = request.getfixturevalue("reference")
    inputs = (
        tokenizer(prompt, return_tensors="pt", padding=True, pad_to_multiple_of=4)
        if len(prompt) < 2
        else tokenizer(prompt, return_tensors="pt")
    )
    valid_length = int(inputs["attention_mask"].sum())
    token_ids = inputs["input_ids"][0, :valid_length].tolist()
    if len(prompt) >= 2:
        assert valid_length == manifest["max_sequence_length"] and valid_length % 4 == 3
    else:
        assert valid_length == 3 and inputs["input_ids"].shape[-1] == 4
    bundle_path = request.getfixturevalue("bundles")(source)
    with evidence_stage("reference"):
        with torch.inference_mode():
            expected = model(**inputs)
    with evidence_stage("native"):
        native_tokens = _native_features(bundle_path, TOKEN_TASK, "--text", prompt)
        native_pool = _native_features(bundle_path, POOL_TASK, "--text", prompt)
        if len(prompt) < 2:
            native_raw = _native_features(
                bundle_path, TOKEN_TASK, "--token-ids", json.dumps(token_ids)
            )
            assert [token["token_id"] for token in native_raw["tokens"]] == token_ids
            assert [token["input_index"] for token in native_raw["tokens"]] == [0] * valid_length
            assert native_raw["values"] == native_tokens["values"]
            record_evidence("pretokenized_input", {"token_ids": token_ids})
    assert native_tokens["task"] == TOKEN_TASK
    assert native_tokens["shape"] == [valid_length, 768]
    native_ids = [token["token_id"] for token in native_tokens["tokens"]]
    assert native_ids == token_ids
    assert [token["input_index"] for token in native_tokens["tokens"]] == [
        -1,
        *([0] * (valid_length - 2)),
        -1,
    ]
    assert [token["token_index"] for token in native_tokens["tokens"]] == list(range(valid_length))
    assert native_pool["task"] == POOL_TASK
    assert native_pool["pooling"] == "cls" and native_pool["normalization"] == "none"
    native_rows = np.asarray(native_tokens["values"], dtype=np.float32).reshape(valid_length, 768)
    native_pooled = np.asarray(native_pool["values"], dtype=np.float32)
    reference_rows = expected.last_hidden_state[0, :valid_length].numpy()
    reference_pooled = expected.pooler_output[0].numpy()
    record_evidence(
        "native", {"token_ids": native_ids, "characters": native_rows, "pooled": native_pooled}
    )
    record_evidence(
        "reference",
        {"reference_ids": token_ids, "characters": reference_rows, "pooled": reference_pooled},
    )
    limit = case.get("max_relative_l2", _RELATIVE_L2)
    _compare(tmp_path, "Character hidden states", native_rows, reference_rows, limit)
    _compare(tmp_path, "CLS pooler output", native_pooled, reference_pooled, limit)
