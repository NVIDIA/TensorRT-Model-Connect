# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline T5Gemma E2E against the pinned Transformers implementation."""

import json
import os
from pathlib import Path
import subprocess

import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

from .reference import load_reference, reference_ids
from .tokenizer_parity import check_tokenizer


ROOT = Path(__file__).parent
FAMILY = "t5gemma"
MANIFEST = json.loads(
    (ROOT / "manifests" / "t5gemma-2b-2b-ul2-it.json").read_text(encoding="utf-8")
)
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _names(values):
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _names(config.getoption("--e2e-model"))
    cases = _names(config.getoption("--e2e-testcase"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            name
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (name := line.strip()) and not name.startswith("#")
        )
    if not models and not cases:
        metafunc.parametrize(
            "case_name", [pytest.param(None, marks=pytest.mark.skip(reason="select an E2E case"))]
        )
        return
    unknown = {name for name in cases - CASES.keys() if name.startswith(f"{FAMILY}-")}
    if unknown:
        raise pytest.UsageError(f"Unknown T5Gemma E2E cases: {sorted(unknown)}")
    family_selected = bool(models.intersection({FAMILY, MANIFEST["name"]}))
    selected = [
        name
        for name in CASES
        if (not models or family_selected or name in models) and (not cases or name in cases)
    ]
    direct = any(
        Path(arg.split("::", 1)[0]).resolve() == Path(__file__).resolve() for arg in config.args
    )
    if not selected and (direct or family_selected or cases.intersection(CASES)):
        raise pytest.UsageError("The supplied T5Gemma E2E selectors did not select a case")
    if cases and not models and not selected:
        selected = [pytest.param(None, id="validate-selection")]
    metafunc.parametrize("case_name", selected)


def _require_selected_cases(request):
    requested = _names(request.config.getoption("--e2e-testcase"))
    if (
        not requested
        or request.config.getoption("--e2e-model")
        or request.config.getoption("--e2e-models-file")
    ):
        return
    selected = {
        name
        for item in request.session.items
        if (getattr(item, "originalname", None) or "").endswith("e2e")
        and (name := getattr(getattr(item, "callspec", None), "params", {}).get("case_name"))
    }
    missing = requested - selected
    if missing:
        pytest.fail(f"E2E testcases match no collected case: {sorted(missing)}")


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"Selected T5Gemma E2E requires {name}"
    path = Path(value).resolve()
    assert path.exists(), f"Selected T5Gemma E2E requires {name} to exist"
    return path


def _source(case):
    path = ROOT / "data" / case["source_file"]
    return path, path.read_bytes().decode("utf-8")


def _invoke_cli(binary, runtime, bundle, source, count, *, top_k):
    return subprocess.run(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            source,
            "--max-new-tokens",
            str(count),
            "--top-k",
            str(top_k),
        ],
        encoding="utf-8",
        capture_output=True,
        timeout=300,
    )


def _run_cli(binary, runtime, bundle, source, count):
    result = _invoke_cli(binary, runtime, bundle, source, count, top_k=1)
    assert result.returncode == 0, result.stderr[-4000:]
    outputs = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(outputs) == 1, result.stdout[-4000:]
    return outputs[0]


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    import torch
    from huggingface_hub import snapshot_download

    directory = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    assert directory.name == MANIFEST["hf_revision"]
    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert torch.cuda.is_available(), "Selected T5Gemma E2E requires a CUDA GPU"
    token = check_tokenizer(
        native_build / "test_t5gemma_tokenizer",
        directory / "tokenizer.json",
        [_source(case)[1] for case in CASES.values()],
    )
    bundle = tmp_path_factory.mktemp(FAMILY) / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=directory,
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        model = load_reference(directory, "cuda")
        yield binary, runtime, bundle, token, model
    finally:
        torch.set_float32_matmul_precision(precision)


def _comparison(tmp_path, native, ids, text):
    expected = {"token_ids": ids, "text": text}
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    actual = {key: native[key] for key in expected}
    actual_path = tmp_path / "native.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False), encoding="utf-8")
    record_evidence("native", actual)
    record_evidence("reference", {"reference_text": text, "reference_ids": ids})
    checks = []
    for key in expected:
        same = int(actual[key] == expected[key])
        checks.append(
            {
                "name": f"{key}_match",
                "label": f"{key.replace('_', ' ')} match",
                "scope": "independent_reference",
                "actual": same,
                "operator": "==",
                "expected": 1,
                "passed": bool(same),
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers FP32 greedy generation",
            "scope": "independent_reference",
            "enforced": True,
            "native": actual_path,
            "reference": path,
            "checks": checks,
        },
    )
    assert actual == expected
    assert text.strip()


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_t5gemma_e2e(case_name, request, tmp_path):
    _require_selected_cases(request)
    if case_name is None:
        pytest.skip("another collected family owns the requested E2E cases")
    binary, runtime, bundle, token, model = request.getfixturevalue("evaluation")
    case = CASES[case_name]
    path, source = _source(case)
    ids = token.encode(source).ids
    assert 0 < len(ids) <= MANIFEST["max_sequence_length"]
    record_evidence(
        "inputs",
        {
            "prompt": source,
            "source_artifact": path,
            "source_token_count": len(ids),
            "token_ids": ids,
        },
    )
    record_evidence(
        "checkpoint",
        {
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
            "precision": MANIFEST["precision"],
        },
    )
    if case_name == "t5gemma-2b-translate":
        invalid = _invoke_cli(binary, runtime, bundle, source, 1, top_k=0)
        assert invalid.returncode != 0
        assert "T5Gemma supports greedy generation only" in invalid.stderr
    with evidence_stage("native"):
        native = _run_cli(binary, runtime, bundle, source, case["max_new_tokens"])
    with evidence_stage("reference"):
        expected_ids = reference_ids(model, ids, case["max_new_tokens"])
    _comparison(tmp_path, native, expected_ids, token.decode(expected_ids))
