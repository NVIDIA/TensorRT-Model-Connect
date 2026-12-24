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
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
    )
}
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS.values() for case in manifest["testcases"]}
# On GB300 with TensorRT 11.5 and Transformers 5.2, both FP32 cases had at most
# 5.25e-6 absolute error. Swapping the first merge's off-diagonal patch order
# yielded at least 12.05 absolute error across those same cases. A testcase may set
# its own bound ("max_logit_error"), as the fp16 and FP8 cases do.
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
    family = {"donut", *MANIFESTS}
    names = [
        name for name, (manifest, _) in CASES.items()
        if (not cases or name in cases) and (not models or models & {"donut", manifest["name"], name})
    ]
    if models and models <= (family | CASES.keys()) and not names:
        raise pytest.UsageError("Donut model and testcase selectors have no common case")
    if not models and not cases:
        names = [pytest.param(name, marks=pytest.mark.skip(reason="select a Donut E2E case")) for name in names]
    metafunc.parametrize("case_name", names)


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True))


@pytest.fixture(scope="module")
def model_artifacts(tmp_path_factory):
    """Build each manifest's bundle on first use; the reference model is loaded once."""
    import torch

    references, bundles = {}, {}

    def artifacts(manifest):
        checkpoint = _checkpoint(manifest)
        if checkpoint not in references:
            references[checkpoint] = load_reference(checkpoint)
        if manifest["name"] not in bundles:
            bundle = tmp_path_factory.mktemp("donut") / manifest["bundle"]
            build(BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            ))
            bundles[manifest["name"]] = bundle
        return bundles[manifest["name"]], *references[checkpoint]

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 8))
    try:
        yield artifacts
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
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
def test_e2e(case_name, model_artifacts, tmp_path):
    import torch

    manifest, case = CASES[case_name]
    max_logit_error = case.get("max_logit_error", MAX_LOGIT_ERROR)
    image_path = TEST_ROOT / case["test_image"]
    record_evidence("inputs", {"image": image_path})
    bundle, reference_model, processor, labels = model_artifacts(manifest)
    with torch.inference_mode():
        reference = reference_model(reference_pixels(processor, image_path))[0].numpy()

    argv = [
        os.environ["TRTMC_BINARY"], "classify", str(bundle),
        "--runtime-root", os.environ["TRTMC_RUNTIME_ROOT"],
        "--task", manifest["task"], "--image", str(image_path),
    ]
    native = subprocess.run(argv, text=True, capture_output=True, timeout=180, check=False)
    record_evidence("native_process", {"argv": argv, "stdout": native.stdout, "stderr": native.stderr})
    native.check_returncode()
    result = json.loads(native.stdout)
    assert result["score_kind"] == "logit"
    assert result["vocabulary_id"] == manifest["hf_id"]
    assert result["labels"] == labels

    scores = np.asarray(result["scores"], dtype=np.float32)
    assert scores.shape == reference.shape == (len(labels),)
    assert np.isfinite(scores).all() and np.isfinite(reference).all()
    predicted = int(np.argmax(scores))
    reference_top = int(np.argmax(reference))
    expected_top = labels.index(case["expected_label"])
    error = float(np.max(np.abs(scores - reference)))
    records = [
        ("maximum_logit_error", error, "<=", max_logit_error, error <= max_logit_error),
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
    print(f"Donut {case_name}: maximum logit error {error:.6g}, top class {labels[predicted]}")
    assert reference_top == expected_top, (case_name, labels[reference_top])
    assert predicted == reference_top
    assert error <= max_logit_error
