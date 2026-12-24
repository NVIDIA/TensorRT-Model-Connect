# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native classification parity against the selected Transformers checkpoint."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import resolve_model
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "convnextv2"
TEST_ROOT = Path(__file__).resolve().parent
# One vehicle PNG and 1,000 logits at the pinned checkpoint: changing the
# Transformers GRN channel mean to a spatial mean gives max abs 7.9733 and
# cosine -0.00185 against the unmodified CPU reference. On one B300 run
# with TensorRT 11.4, the healthy FP32 engine gives max abs 2.862e-6 and cosine
# above 0.99999999 on the same case. A testcase may set its own bounds
# ("max_absolute_error", "min_cosine"), as the fp16 and FP8 cases do.
MAX_ABSOLUTE_ERROR = 1e-3
MIN_COSINE = 0.99999


def _case_index():
    result = {}
    for path in sorted((TEST_ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        for case in manifest["testcases"]:
            assert case["name"] not in result
            result[case["name"]] = (manifest, case)
    return result


CASES = _case_index()


def _values(config, option):
    return {
        value.strip()
        for raw in config.getoption(option) or []
        for value in raw.split(",")
        if value.strip()
    }


def _selected_case_names(selected_models, selected_cases):
    owned = {FAMILY}
    names = []
    for name, (manifest, _) in CASES.items():
        owned.update((manifest["name"], name))
        if selected_models and not {FAMILY, manifest["name"], name} & selected_models:
            continue
        if selected_cases and name not in selected_cases:
            continue
        names.append(name)
    if not names and selected_cases and selected_models & owned:
        raise pytest.UsageError("ConvNeXt V2 selection matches none of its testcases")
    return names


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    selected_models = _values(config, "--e2e-model")
    selected_cases = _values(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        selected_models.update(Path(models_file).read_text(encoding="utf-8").split())
    cases = _selected_case_names(selected_models, selected_cases)
    if not (selected_models or selected_cases):
        cases = [
            pytest.param(name, marks=pytest.mark.skip(reason="select an explicit E2E case"))
            for name in cases
        ]
    elif selected_cases and not selected_models and not cases:
        # Even a typo-only selection needs a test to check collection-wide ownership.
        cases = [pytest.param(None, id="other-family-selection")]
    metafunc.parametrize("case_name", cases)


def _missing_case_names(requested, items):
    collected = set()
    for item in items:
        params = getattr(getattr(item, "callspec", None), "params", {})
        name = getattr(item, "originalname", "") or ""
        if re.fullmatch(r"test_.*e2e", name) and params.get("case_name") is not None:
            collected.add(params["case_name"])
    return sorted(requested - collected)


def _reference(model_dir, path):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, ConvNextV2ForImageClassification

    processor = AutoImageProcessor.from_pretrained(model_dir, use_fast=False, local_files_only=True)
    model = ConvNextV2ForImageClassification.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
    ).eval()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    with Image.open(path) as image, torch.inference_mode():
        pixels = processor(images=image.convert("RGB"), return_tensors="pt")
        logits = model(**pixels).logits[0].numpy()
    return logits, [model.config.id2label[index] for index in range(len(logits))]


def _logit_cosine(scores, reference):
    scores = scores.astype(np.float64)
    reference = reference.astype(np.float64)
    scale = np.linalg.norm(scores) * np.linalg.norm(reference)
    assert scale > 0.0, "cosine requires nonzero logit vectors"
    return float(np.clip(np.dot(scores, reference) / scale, -1.0, 1.0))


def _record_comparison(tmp_path, scores, expected, labels, top, checks):
    native_path = tmp_path / "native-logits.npy"
    reference_path = tmp_path / "reference-logits.npy"
    np.save(native_path, scores)
    np.save(reference_path, expected)
    record_evidence("native", {"label": labels[top], "top_class": top, "logits": scores})
    ref_top = int(expected.argmax())
    record_evidence(
        "reference",
        {
            "label": labels[ref_top],
            "top_class": ref_top,
            "logits": expected,
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers ConvNeXt V2 FP32 logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "scope": "independent_reference",
                    "actual": actual,
                    "operator": operator,
                    "expected": limit,
                    "passed": passed,
                }
                for name, actual, operator, limit, passed in checks
            ],
        },
    )


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
def test_e2e(case_name, request, tmp_path):
    requested = _values(request.config, "--e2e-testcase")
    if requested:
        missing = _missing_case_names(requested, request.session.items)
        if missing:
            pytest.fail(f"--e2e-testcase names no E2E case of this session: {', '.join(missing)}")
    if case_name is None:
        pytest.skip("the E2E selection matches a different family")
    manifest, case = CASES[case_name]
    max_absolute_error = case.get("max_absolute_error", MAX_ABSOLUTE_ERROR)
    min_cosine = case.get("min_cosine", MIN_COSINE)
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    model_dir = resolve_model(manifest["hf_id"], manifest["hf_revision"])
    bundle = tmp_path / manifest["bundle"]
    path = TEST_ROOT / case["test_image"]
    record_evidence("inputs", {"image": path})
    expected, labels = _reference(model_dir, path)
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=manifest["family"],
            task=manifest["task"],
            precision=manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )
    result = subprocess.run(
        [
            str(binary),
            "classify",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--task",
            manifest["task"],
            "--image",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    record_evidence(
        "native_process",
        {
            "argv": result.args,
            "stdout": result.stdout,
            "stderr": result.stderr,
        },
    )
    payload = json.loads(result.stdout)
    assert payload["score_kind"] == "logit"
    assert payload["labels"] == labels
    assert payload["vocabulary_id"] == manifest["hf_id"]
    scores = np.asarray(payload["scores"], dtype=np.float32)
    assert scores.shape == expected.shape == (1000,)
    assert np.isfinite(scores).all() and np.isfinite(expected).all()
    error = float(np.max(np.abs(scores - expected)))
    cosine = _logit_cosine(scores, expected)
    top, ref_top = int(scores.argmax()), int(expected.argmax())
    checks = [
        ("max_absolute_logit_error", error, "<=", max_absolute_error, error <= max_absolute_error),
        ("logit_cosine", cosine, ">=", min_cosine, cosine >= min_cosine),
        ("top_class", top, "==", ref_top, top == ref_top),
    ]
    _record_comparison(tmp_path, scores, expected, labels, top, checks)
    assert all(check[-1] for check in checks), checks
    print(
        f"ConvNeXt V2 {case_name}: max absolute logit error {error:.6g}, cosine {cosine:.8f}, "
        f"top class {top} ({labels[top]})"
    )
