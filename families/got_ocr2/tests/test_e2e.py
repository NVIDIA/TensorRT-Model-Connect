# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the original checkpoint and compare every greedy continuation token."""

import gc
import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

from families.got_ocr2.config import IMAGE_TOKENS
from families.got_ocr2.model import runtime_config
from families.got_ocr2.tests.reference import generate, prepare

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifests/got-ocr-2.0-hf-fp32.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _names(values):
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection_decision(models, testcases, case, collected, enabled):
    local = {MANIFEST["family"], MANIFEST["hf_id"], MANIFEST["name"], case}
    if models.intersection(local) and testcases and case not in testcases:
        raise ValueError("Selected GOT-OCR 2.0 model does not own a requested testcase")
    if testcases - collected:
        raise ValueError(f"Uncollected E2E case: {sorted(testcases - collected)}")
    return bool(
        (not models or models.intersection(local))
        and (not testcases or case in testcases)
        and (models or testcases or enabled)
    )


def _require_selected(request, case):
    config = request.config
    models = list(config.getoption("--e2e-model", default=[]) or [])
    testcases = _names(config.getoption("--e2e-testcase", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.extend(line for line in Path(models_file).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    collected = set()
    for item in request.session.items:
        params = getattr(item, "callspec", None)
        if item.get_closest_marker("e2e") is not None and params is not None:
            collected.add(params.id)
            collected.update(value for value in params.params.values() if isinstance(value, str))
    enabled = os.environ.get("TRTMC_E2E") == "1"
    if not _selection_decision(_names(models), testcases, case, collected, enabled):
        pytest.skip("This pinned GOT-OCR 2.0 E2E case was not selected")


def _required_path(variable, *, directory=False):
    value = os.environ.get(variable)
    assert value, f"Selected E2E requires {variable}"
    path = Path(value).resolve()
    assert path.is_dir() if directory else path.is_file(), path
    return path


def _run_json(args, output, *, separate_output=False):
    log = output.with_suffix(".stdout.log") if separate_output else output
    error_log = output.with_suffix(".stderr.log")
    try:
        with log.open("w") as stdout, error_log.open("w") as stderr:
            subprocess.run([str(arg) for arg in args], check=True, stdout=stdout, stderr=stderr, timeout=900)
    finally:
        record_evidence(output.stem + "_logs", {"stdout": log, "stderr": error_log})
    return json.loads(output.read_text())


def _normalize_transcript(text):
    return " ".join(text.casefold().split())


def _expected(checkpoint, image, manifest, case):
    import torch

    processor, inputs = prepare(checkpoint, image)
    runtime = runtime_config(checkpoint, manifest["max_sequence_length"])
    prompt = runtime["prompt_prefix_ids"] + [runtime["image_token_id"]] * IMAGE_TOKENS + runtime["prompt_suffix_ids"]
    assert inputs.input_ids.tolist() == [prompt]
    assert tuple(inputs.pixel_values.shape) == (1, 3, 1024, 1024)
    reference = generate(checkpoint, processor, inputs, case["max_new_tokens"], "cuda")
    assert reference["transformers_version"] == case["reference_transformers_version"]
    assert reference["precision"] == case["reference_precision"] == manifest["precision"]
    assert 0 < len(reference["token_ids"]) <= case["max_new_tokens"]
    assert reference["token_ids"][-1] in runtime["eos_token_ids"]
    # The pinned reference splits the fixture's INVOICE into two words.
    assert _normalize_transcript(reference["text"]) == _normalize_transcript(case["reference_transcript"])
    del inputs
    gc.collect()
    torch.cuda.empty_cache()
    return reference


def _record_comparison(label, native_path, reference_path, native, reference, case=None):
    agreement = int(native["token_ids"] == reference["token_ids"] and native["text"] == reference["text"])
    checks = [{"name": "exact_transcript_and_tokens", "label": "Exact transcript and token agreement",
               "scope": "independent_reference", "actual": agreement, "operator": "==", "expected": 1,
               "passed": agreement == 1}]
    if case is not None:
        visible = _normalize_transcript(reference["text"]) == _normalize_transcript(case["reference_transcript"])
        checks.append({"name": "manifest_transcript", "label": "Output matches the pinned reference transcript",
                       "scope": "contract", "actual": visible, "operator": "==", "expected": True, "passed": visible})
    record_evidence("reference_comparison", {
        "label": label, "scope": "independent_reference", "enforced": True,
        "native": native_path, "reference": reference_path, "checks": checks,
    })


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp32")
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_got_ocr2_e2e(case_name, tmp_path, request):
    _require_selected(request, case_name)
    from huggingface_hub import snapshot_download

    case = CASES[case_name]
    checkpoint = Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))
    image = ROOT / case["test_image"]
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT", directory=True)
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR", directory=True)
    assert image.is_file()
    record_evidence("inputs", {"image": image, "prompt": case["prompt"]})
    record_evidence("checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]})
    with evidence_stage("official_transformers"):
        reference = _expected(checkpoint, image, MANIFEST, case)
        record_evidence("reference", reference)
        reference_path = tmp_path / "reference.json"
        reference_path.write_text(json.dumps(reference))
    with evidence_stage("public_bundle_build"):
        bundle = tmp_path / MANIFEST["bundle"]
        build(BuildRequest(model_dir=checkpoint, output_path=bundle, family=MANIFEST["family"],
                           task=MANIFEST["task"], precision=MANIFEST["precision"],
                           max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    with evidence_stage("native_cli_and_sdk"):
        native_path = tmp_path / "cli-output.json"
        native = _run_json([binary, "run", bundle, "--runtime-root", runtime_root, "--image", image,
                            "--prompt", case["prompt"], "--max-new-tokens", case["max_new_tokens"]], native_path)
        record_evidence("native", native)
        assert native["token_ids"] == reference["token_ids"]
        assert native["text"] == reference["text"]
        _record_comparison("CLI", native_path, reference_path, native, reference, case)
        for api in ("c", "cpp"):
            executable = native_build / f"test_got_ocr2_sdk_{api}"
            assert executable.is_file()
            output = tmp_path / f"sdk-{api}-output.json"
            actual = _run_json([executable, bundle, runtime_root, image, case["max_new_tokens"], output],
                               output, separate_output=True)
            record_evidence(f"sdk_{api}", actual)
            assert actual["token_ids"] == reference["token_ids"]
            assert actual["text"] == reference["text"]
            _record_comparison(f"SDK {api}", output, reference_path, actual, reference)
            assert actual["result_retained_after_model_release"] is True
            if api == "cpp":
                assert actual["repeat_matches"] is True and actual["rejection_recovery"] is True
