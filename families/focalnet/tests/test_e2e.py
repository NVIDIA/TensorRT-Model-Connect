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
from tools.e2e_evidence import record_evidence

TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# On one pinned checkpoint and the case image, independent FP32 reference controls
# give max logit errors of 0.042 (global gate removed) and 7.30 (local gates swapped).
# Their cosine similarities are 0.999950 and 0.263170, respectively. A case may set its
# own bounds ("max_abs_error", "min_cosine"); the defaults are the FP32 bounds.
MAX_ABSOLUTE_ERROR = 1e-3
MIN_COSINE = 0.99999


def _values(config, option):
    return {
        value.strip()
        for raw in config.getoption(option) or []
        for value in raw.split(",")
        if value.strip()
    }


def _selected_case_names(selected_models, selected_cases):
    names = [
        case["name"]
        for manifest in MANIFESTS
        if not selected_models or {manifest["family"], manifest["name"]} & selected_models
        for case in manifest["testcases"]
    ]
    if selected_cases:
        chosen = [name for name in names if name in selected_cases]
        if names and not chosen and selected_models:
            raise pytest.UsageError("FocalNet Tiny selection matches none of its testcases")
        return chosen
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
    from transformers import BitImageProcessor, FocalNetForImageClassification

    processor = BitImageProcessor.from_pretrained(model_dir, local_files_only=True)
    model = FocalNetForImageClassification.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=False,
        dtype=torch.float32,
    ).eval()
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
    record_evidence("native", {"text": labels[top], "top_class": top, "logits": scores})
    ref_top = int(expected.argmax())
    record_evidence(
        "reference",
        {
            "reference_text": labels[ref_top],
            "top_class": ref_top,
            "logits": expected,
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers FocalNet Tiny FP32 logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": name.replace("_", " ").capitalize(),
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
def test_e2e(case_name, request, tmp_path):
    requested = _values(request.config, "--e2e-testcase")
    if requested:
        missing = _missing_case_names(requested, request.session.items)
        if missing:
            pytest.fail(f"--e2e-testcase names no E2E case of this session: {', '.join(missing)}")
    if case_name is None:
        pytest.skip("the E2E selection matches a different family")
    manifest, case = CASES[case_name]
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    from huggingface_hub import snapshot_download

    model_dir = Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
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
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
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
    max_error = case.get("max_abs_error", MAX_ABSOLUTE_ERROR)
    min_cosine = case.get("min_cosine", MIN_COSINE)
    error = float(np.max(np.abs(scores - expected)))
    cosine = _logit_cosine(scores, expected)
    top, ref_top = int(scores.argmax()), int(expected.argmax())
    checks = [
        (
            "max_absolute_logit_error",
            error,
            "<=",
            max_error,
            error <= max_error,
        ),
        ("logit_cosine", cosine, ">=", min_cosine, cosine >= min_cosine),
        ("top_class", top, "==", ref_top, top == ref_top),
    ]
    _record_comparison(tmp_path, scores, expected, labels, top, checks)
    assert all(check[-1] for check in checks), checks
    print(
        f"FocalNet Tiny {case_name}: max absolute logit error {error:.6g}, cosine {cosine:.8f}, "
        f"top class {top} ({labels[top]})"
    )
