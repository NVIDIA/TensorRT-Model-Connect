# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the build, bundle, runtime and classification CLI with real forms."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

from .reference import load_reference, reference_pixels

TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((TEST_ROOT / "manifests/donut-irs-tax-docs-classifier.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
# On GB300 with TensorRT 11.5 and Transformers 5.2, both cases had at most
# 5.25e-6 absolute error. Swapping the first merge's off-diagonal patch order
# yielded at least 12.05 absolute error across those same cases.
MAX_LOGIT_ERROR = 1e-3


def _options(config, name):
    return {word.strip() for arg in config.getoption(name) for word in arg.split(",") if word.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = _options(metafunc.config, "--e2e-model")
    cases = _options(metafunc.config, "--e2e-testcase")
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(line.strip() for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    family = {MANIFEST["name"], MANIFEST["family"]}
    names = [
        name for name in CASES
        if (not cases or name in cases) and (not models or models & (family | {name}))
    ]
    if models and models <= (family | CASES.keys()) and not names:
        raise pytest.UsageError("Donut model and testcase selectors have no common case")
    if not models and not cases:
        names = [pytest.param(name, marks=pytest.mark.skip(reason="select a Donut E2E case")) for name in names]
    metafunc.parametrize("case_name", names)


@pytest.fixture(scope="module")
def model_artifacts(tmp_path_factory):
    import torch
    from huggingface_hub import snapshot_download

    checkpoint = Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))
    bundle = tmp_path_factory.mktemp("donut") / MANIFEST["bundle"]
    build(BuildRequest(
        model_dir=checkpoint,
        output_path=bundle,
        family=MANIFEST["family"],
        task=MANIFEST["task"],
        precision=MANIFEST["precision"],
        tensor_parallel_size=MANIFEST["tensor_parallel_size"],
    ))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 8))
    try:
        yield bundle, *load_reference(checkpoint)
    finally:
        torch.set_num_threads(previous_threads)


def _summary(scores, labels):
    return {
        "top_class": int(np.argmax(scores)),
        "label": labels[int(np.argmax(scores))],
        "logits": [float(score) for score in scores],
        "top_three": [{"label": labels[index], "logit": float(scores[index])} for index in np.argsort(-scores)[:3]],
    }


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_e2e(case_name, model_artifacts, tmp_path):
    import torch

    case = CASES[case_name]
    image_path = TEST_ROOT / case["test_image"]
    record_evidence("inputs", {"image": image_path})
    bundle, reference_model, processor, labels = model_artifacts
    with torch.inference_mode():
        reference = reference_model(reference_pixels(processor, image_path))[0].numpy()

    argv = [
        os.environ["TRTMC_BINARY"], "classify", str(bundle),
        "--runtime-root", os.environ["TRTMC_RUNTIME_ROOT"],
        "--task", MANIFEST["task"], "--image", str(image_path),
    ]
    native = subprocess.run(argv, text=True, capture_output=True, timeout=180, check=False)
    record_evidence("native_process", {"argv": argv, "stdout": native.stdout, "stderr": native.stderr})
    native.check_returncode()
    result = json.loads(native.stdout)
    assert result["score_kind"] == "logit"
    assert result["vocabulary_id"] == MANIFEST["hf_id"]
    assert result["labels"] == labels

    scores = np.asarray(result["scores"], dtype=np.float32)
    assert scores.shape == reference.shape == (len(labels),)
    assert np.isfinite(scores).all() and np.isfinite(reference).all()
    predicted = int(np.argmax(scores))
    reference_top = int(np.argmax(reference))
    expected_top = labels.index(case["expected_label"])
    error = float(np.max(np.abs(scores - reference)))
    records = [
        ("maximum_logit_error", error, "<=", MAX_LOGIT_ERROR, error <= MAX_LOGIT_ERROR),
        ("top_class_agrees_with_reference", predicted, "==", reference_top, predicted == reference_top),
        ("reference_class_matches_form", reference_top, "==", expected_top, reference_top == expected_top),
    ]
    native_path, reference_path = tmp_path / "native-logits.npy", tmp_path / "reference-logits.npy"
    np.save(native_path, scores)
    np.save(reference_path, reference)
    record_evidence("native", _summary(scores, labels))
    record_evidence("reference", _summary(reference, labels))
    record_evidence("reference_comparison", {
        "label": "Transformers Donut-Swin FP32 class logits",
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            {"name": name, "label": name.replace("_", " "), "scope": "independent_reference",
             "actual": actual, "operator": operator, "expected": expected, "passed": passed}
            for name, actual, operator, expected, passed in records
        ],
    })
    assert reference_top == expected_top, (case_name, labels[reference_top])
    assert predicted == reference_top
    assert error <= MAX_LOGIT_ERROR
