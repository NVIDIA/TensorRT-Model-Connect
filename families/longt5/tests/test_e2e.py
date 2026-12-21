# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned LongT5 reference comparisons through the CLI and both SDKs.

Oracles: a case without ``logit_margin`` (float32 bundle) must generate exactly the float32
transformers model's greedy tokens and text. A case with ``logit_margin`` (bf16 and
quantized bundles, whose rounding can flip a near tie) passes when every generated token is
within that margin of the float32 model's largest logit given the same source and the
bundle's own earlier tokens, and both SDKs return the CLI's tokens and text.
"""

import json
import os
import subprocess
from pathlib import Path

import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

from families.longt5.reference.model import greedy_gaps, load_reference, reference_ids
from .tokenizer_parity import check_tokenizer


ROOT = Path(__file__).parent
FAMILY = "longt5"
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / "manifests").glob("*.json"))
    )
}
# Every manifest builds the same pinned checkpoint, at its own precision.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS.values()}) == 1
OWNER = {case["name"]: m for m in MANIFESTS.values() for case in m["testcases"]}
CASES = {case["name"]: case for m in MANIFESTS.values() for case in m["testcases"]}
assert len(CASES) == sum(len(m["testcases"]) for m in MANIFESTS.values())
CHECKPOINT = next(iter(MANIFESTS.values()))


def _selector_set(items) -> set[str]:
    return {name.strip() for item in items or () for name in str(item).split(",") if name.strip()}


def _matching_cases(models, cases, *, targeted) -> list[str]:
    allowed = [
        name for name in CASES
        if not models or models.intersection((FAMILY, OWNER[name]["name"], name))
    ]
    selected = [name for name in allowed if not cases or name in cases]
    model_names = {FAMILY, *MANIFESTS, *CASES}
    for kind, unsupported in (("model", models - model_names), ("testcase", cases - CASES.keys())):
        unknown = {name for name in unsupported if name.startswith(f"{FAMILY}-")}
        if unknown:
            raise pytest.UsageError(f"unknown LongT5 E2E {kind}: {', '.join(sorted(unknown))}")
    explicitly_named = models.intersection(model_names)
    excluded = cases.intersection(CASES) - set(allowed)
    if excluded or (not selected and (explicitly_named or targeted)):
        raise pytest.UsageError("the supplied E2E selectors did not select the requested LongT5 cases")
    return selected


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
    config = metafunc.config
    models, cases = _selection(config)
    if not models and not cases:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selector required"))
            for name in CASES
        ]
    else:
        targeted = any(
            Path(argument.split("::", 1)[0]).resolve() == Path(__file__).resolve()
            for argument in config.args
        )
        selected = _matching_cases(models, cases, targeted=targeted)
        if not selected and not models:
            # Keep a collection item that can check ownership before loading any resources.
            selected = [pytest.param(None, id="validate-selection")]
    metafunc.parametrize("case_name", selected)


def _uncollected_cases(requested, items) -> set[str]:
    known = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        if not name.startswith("test_") or not name.endswith("e2e"):
            continue
        case = getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
        if isinstance(case, str):
            known.add(case)
    return requested - known


def _required_path(key: str) -> Path:
    value = os.environ.get(key)
    assert value, f"selected LongT5 E2E requires {key}"
    path = Path(value).resolve()
    assert path.exists(), f"selected LongT5 E2E requires an existing {key}"
    return path


def _run_json(args, runtime_root):
    env = os.environ.copy()
    paths = [str(runtime_root), env.get("LD_LIBRARY_PATH")]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(path for path in paths if path)
    result = subprocess.run(args, capture_output=True, text=True, env=env, timeout=300)
    assert result.returncode == 0, result.stderr[-4000:]
    items = [
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    ]
    assert len(items) == 1, result.stdout[-4000:]
    return items[0]


def _source(case):
    path = ROOT / "data" / case["source_file"]
    return path, path.read_bytes().decode("utf-8")


@pytest.fixture(scope="module")
def longt5_checkpoint(tmp_path_factory):
    import torch
    from huggingface_hub import snapshot_download
    from tokenizers import Tokenizer

    directory = Path(
        snapshot_download(
            repo_id=CHECKPOINT["hf_id"], revision=CHECKPOINT["hf_revision"], local_files_only=True
        )
    )
    assert directory.name == CHECKPOINT["hf_revision"]
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    binary = _required_path("TRTMC_BINARY")
    native_dir = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert (runtime / "libtrtmc_model_longt5.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    assert torch.cuda.is_available(), "selected LongT5 E2E requires a CUDA GPU"
    output = tmp_path_factory.mktemp(FAMILY)
    check_tokenizer(
        native_dir / "test_longt5_tokenizer",
        directory / "tokenizer.json",
        output / "tokenizer.json",
        [_source(case)[1] for case in CASES.values()],
    )
    bundles = {}

    def bundle(manifest):
        """Build each manifest's bundle once, when its first case runs."""
        if manifest["name"] not in bundles:
            path = output / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=directory, output_path=path, family=FAMILY,
                    task=manifest["task"], backend="trt", precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            bundles[manifest["name"]] = path
        return bundles[manifest["name"]]

    matmul_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        reference = load_reference(directory, "cuda")
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        yield binary, native_dir, runtime, bundle, reference, tokenizer
    finally:
        torch.set_float32_matmul_precision(matmul_precision)


def _check_outputs(output_dir, label, native_ids, native_text, reference_path, reference_ids,
                   reference_text):
    actual_path = output_dir / f"{label}.json"
    actual_path.write_text(
        json.dumps({"token_ids": native_ids, "text": native_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        left != right for left, right in zip(native_ids, reference_ids)
    )
    mismatches = {
        "token_mismatches": token_mismatches,
        "text_mismatches": int(native_text != reference_text),
    }
    record_evidence("reference_comparison", {
        "label": label, "scope": "independent_reference", "enforced": True,
        "native": actual_path, "reference": reference_path,
        "checks": [
            {"name": name, "label": name.replace("_", " "), "scope": "independent_reference",
             "actual": count, "operator": "==", "expected": 0, "passed": count == 0}
            for name, count in mismatches.items()
        ],
    })
    assert native_ids == reference_ids
    assert native_text == reference_text


def _check_near_greedy(output_dir, label, native_ids, native_text, cli_ids, cli_text, gaps,
                       margin, *, count, eos, decoded):
    """A bf16 or quantized bundle: near-greedy against the reference, CLI == SDK."""
    actual_path = output_dir / f"{label}.json"
    actual_path.write_text(
        json.dumps({"token_ids": native_ids, "text": native_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    checks = {
        "greedy_logit_gap": (max(gaps), "<=", margin),
        "stops_at_cap_or_eos": (int(len(native_ids) == count or native_ids[-1] == eos), "==", 1),
        "text_is_the_token_decoding": (int(native_text == decoded), "==", 1),
        "same_as_cli": (int(native_ids == cli_ids and native_text == cli_text), "==", 1),
    }
    record_evidence("reference_comparison", {
        "label": label, "scope": "independent_reference", "enforced": True,
        "native": actual_path, "reference": output_dir / "reference.json",
        "checks": [
            {"name": name, "label": name.replace("_", " "), "scope": "independent_reference",
             "actual": actual, "operator": operator, "expected": expected,
             "passed": actual <= expected if operator == "<=" else actual == expected}
            for name, (actual, operator, expected) in checks.items()
        ],
    })
    assert max(gaps) <= margin, f"{label}: greedy logit gap {max(gaps):.4g} > {margin}"
    assert len(native_ids) == count or native_ids[-1] == eos
    assert native_text == decoded
    assert native_ids == cli_ids and native_text == cli_text


def test_longt5_reference_e2e(case_name, request, tmp_path):
    models, requested = _selection(request.config)
    if requested and not models:
        missing = _uncollected_cases(requested, request.session.items)
        if missing:
            pytest.fail(f"E2E testcases match no collected case: {sorted(missing)}")
    if case_name is None:
        pytest.skip("another collected family owns the requested E2E cases")
    case = CASES[case_name]
    manifest = OWNER[case_name]
    binary, native_dir, runtime, bundle_for, reference, tokenizer = request.getfixturevalue(
        "longt5_checkpoint"
    )
    bundle = bundle_for(manifest)
    path, source = _source(case)
    source_ids = tokenizer.encode(source).ids
    count = case["max_new_tokens"]
    lower, upper = case["source_token_range"]
    assert lower <= len(source_ids) <= upper

    record_evidence("inputs", {
        "prompt": source, "source_file": path.name, "source_artifact": path,
        "source_token_count": len(source_ids), "token_ids": source_ids,
    })
    record_evidence("checkpoint", {
        "hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"],
        "precision": manifest["precision"], "quantization": manifest.get("quantization"),
    })
    with evidence_stage("native"):
        native = _run_json([
            str(binary), "run", str(bundle), "--runtime-root", str(runtime), "--prompt", source,
            "--max-new-tokens", str(count), "--top-k", "1",
        ], runtime)
    native_ids = native["token_ids"]
    native_text = native["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    assert native_text.strip()
    sdk = {
        language: _run_json(
            [str(native_dir / f"test_longt5_sdk_{language}"), str(bundle), str(runtime), source,
             str(count)],
            runtime,
        )
        for language in ("c", "cpp")
    }
    for actual in sdk.values():
        assert actual["task"] == manifest["task"]
    reference_path = tmp_path / "reference.json"

    if "logit_margin" in case:
        with evidence_stage("reference"):
            gaps = greedy_gaps(reference, source_ids, native_ids)
        record_evidence("reference", {"logit_gaps": gaps})
        reference_path.write_text(json.dumps({"logit_gaps": gaps}), encoding="utf-8")
        print(f"{case_name}: largest greedy logit gap {max(gaps):.4g} "
              f"(bound {case['logit_margin']}), {len(native_ids)} tokens")
        rules = dict(count=count, eos=reference.config.eos_token_id,
                     decoded=tokenizer.decode(native_ids))
        _check_near_greedy(tmp_path, "CLI", native_ids, native_text, native_ids, native_text,
                           gaps, case["logit_margin"], **rules)
        for language, actual in sdk.items():
            _check_near_greedy(tmp_path, f"SDK-{language}", actual["tokens"], actual["text"],
                               native_ids, native_text, gaps, case["logit_margin"], **rules)
        return

    with evidence_stage("reference"):
        expected_ids = reference_ids(reference, source_ids, count)
        reference_text = tokenizer.decode(expected_ids)
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": expected_ids})
    reference_path.write_text(
        json.dumps({"token_ids": expected_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    _check_outputs(tmp_path, "CLI", native_ids, native_text,
                   reference_path, expected_ids, reference_text)
    for language, actual in sdk.items():
        _check_outputs(tmp_path, f"SDK-{language}", actual["tokens"], actual["text"],
                       reference_path, expected_ids, reference_text)
