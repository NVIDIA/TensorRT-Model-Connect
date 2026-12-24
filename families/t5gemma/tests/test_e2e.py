# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline T5Gemma E2E against the pinned Transformers implementation.

Oracles: a case without ``logit_margin`` (FP32 bundle) must generate exactly the FP32
Transformers model's greedy tokens and text. A case with ``logit_margin`` (bf16 and FP8
bundles, whose rounding can flip a near tie) passes when every generated token is within that
margin of the FP32 model's largest logit given the same source and the bundle's own earlier
tokens.
"""

import json
import os
from pathlib import Path
import subprocess

import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

from .reference import greedy_gaps, load_reference, reference_ids
from .tokenizer_parity import check_tokenizer


ROOT = Path(__file__).parent
FAMILY = "t5gemma"
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
# Every manifest builds the same pinned checkpoint, at its own precision.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS.values()}) == 1
MANIFEST = MANIFESTS["t5gemma-2b-2b-ul2-it"]
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}
CASES = {case["name"]: case for m in MANIFESTS.values() for case in m["testcases"]}
assert len(CASES) == sum(len(m["testcases"]) for m in MANIFESTS.values())


def _variant(manifest):
    return manifest["precision"], manifest.get("quantization") or "none"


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
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    family_selected = FAMILY in models
    selected = [
        name
        for name in CASES
        if (variant is None or _variant(OWNER[name]) == variant)
        and (not models or family_selected or name in models or OWNER[name]["name"] in models)
        and (not cases or name in cases)
    ]
    direct = any(
        Path(arg.split("::", 1)[0]).resolve() == Path(__file__).resolve() for arg in config.args
    )
    named = family_selected or models.intersection(MANIFESTS) or cases.intersection(CASES)
    if not selected and variant is None and (direct or named):
        raise pytest.UsageError("The supplied T5Gemma E2E selectors did not select a case")
    if not selected:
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
    output = tmp_path_factory.mktemp(FAMILY)
    bundles = {}

    def bundle(manifest):
        """Build each manifest's bundle once, when its first case runs."""
        if manifest["name"] not in bundles:
            path = output / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=directory,
                    output_path=path,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            bundles[manifest["name"]] = path
        return bundles[manifest["name"]]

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


def _near_greedy(tmp_path, native, gaps, margin, *, count, eos, decoded):
    """A bf16 or FP8 bundle: every token near the FP32 reference's greedy choice."""
    ids, text = native["token_ids"], native["text"]
    actual_path = tmp_path / "native.json"
    actual_path.write_text(
        json.dumps({"token_ids": ids, "text": text}, ensure_ascii=False), encoding="utf-8"
    )
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps({"logit_gaps": gaps}), encoding="utf-8")
    record_evidence("native", {"token_ids": ids, "text": text})
    record_evidence("reference", {"logit_gaps": gaps})
    checks = {
        "greedy_logit_gap": (max(gaps), "<=", margin),
        "stops_at_cap_or_eos": (int(len(ids) == count or ids[-1] in eos), "==", 1),
        "text_is_the_token_decoding": (int(text == decoded), "==", 1),
    }
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers FP32 logits on the native tokens",
            "scope": "independent_reference",
            "enforced": True,
            "native": actual_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": name.replace("_", " "),
                    "scope": "independent_reference",
                    "actual": actual,
                    "operator": operator,
                    "expected": expected,
                    "passed": actual <= expected if operator == "<=" else actual == expected,
                }
                for name, (actual, operator, expected) in checks.items()
            ],
        },
    )
    assert max(gaps) <= margin, f"greedy logit gap {max(gaps):.4g} > {margin}"
    assert len(ids) == count or ids[-1] in eos
    assert text == decoded
    assert text.strip()


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_t5gemma_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="bf16")
def test_t5gemma_bf16_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="bf16", quantization="fp8")
def test_t5gemma_fp8_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


def _check_case(case_name, request, tmp_path):
    _require_selected_cases(request)
    if case_name is None:
        pytest.skip("another collected family owns the requested E2E cases")
    binary, runtime, bundle_for, token, model = request.getfixturevalue("evaluation")
    case = CASES[case_name]
    manifest = OWNER[case_name]
    bundle = bundle_for(manifest)
    path, source = _source(case)
    ids = token.encode(source).ids
    assert 0 < len(ids) <= manifest["max_sequence_length"]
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
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
            "quantization": manifest.get("quantization"),
        },
    )
    if case_name == "t5gemma-2b-translate":
        invalid = _invoke_cli(binary, runtime, bundle, source, 1, top_k=0)
        assert invalid.returncode != 0
        assert "T5Gemma supports greedy generation only" in invalid.stderr
    count = case["max_new_tokens"]
    with evidence_stage("native"):
        native = _run_cli(binary, runtime, bundle, source, count)
    if "logit_margin" in case:
        with evidence_stage("reference"):
            gaps = greedy_gaps(model, ids, native["token_ids"])
        print(
            f"{case_name}: largest greedy logit gap {max(gaps):.4g} "
            f"(bound {case['logit_margin']}), {len(native['token_ids'])} tokens"
        )
        eos = model.generation_config.eos_token_id
        _near_greedy(
            tmp_path,
            native,
            gaps,
            case["logit_margin"],
            count=count,
            eos=eos if isinstance(eos, list) else [eos],
            decoded=token.decode(native["token_ids"]),
        )
        return
    with evidence_stage("reference"):
        expected_ids = reference_ids(model, ids, count)
    _comparison(tmp_path, native, expected_ids, token.decode(expected_ids))
