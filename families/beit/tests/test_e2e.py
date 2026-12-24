# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native image classification Task with Transformers BEiT."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "beit"
TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# On a GB300 with TensorRT 11.4.0.106 and Transformers 5.2.0, the largest FP32
# logit errors were 2.48e-6 for invoice and 2.46e-5 for letter. In the reference,
# omitting either LayerScale branch or pooling CLS changed a logit by at least
# 2.90 on each of these two documents. A case may set its own bound
# (``max_logit_error``), as the fp16 cases do.
MAX_LOGIT_ERROR = 1e-3


def _values(config, name):
    return {
        item.strip()
        for value in config.getoption(name) or []
        for item in value.split(",")
        if item.strip()
    }


def _selected_case_names(models, names):
    selectors = {FAMILY} | {manifest["name"] for manifest in MANIFESTS}
    selected = [
        name
        for name, (manifest, _) in CASES.items()
        if (not names or name in names)
        and (not models or bool({FAMILY, manifest["name"], name} & models))
    ]
    if names and (selectors | CASES.keys()) & models and not selected:
        raise pytest.UsageError("DiT selection matches no BEiT testcase")
    return selected


def _missing_case_names(requested, items):
    collected = set()
    for item in items:
        original_name = getattr(item, "originalname", "") or ""
        case_name = getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
        if case_name is not None and re.fullmatch(r"test_.*e2e", original_name):
            collected.add(case_name)
    return sorted(requested - collected)


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _values(config, "--e2e-model")
    names = _values(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    selected = _selected_case_names(models, names)
    if not (models or names):
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="select an E2E case"))
            for name in selected
        ]
    elif names and not models and not selected:
        selected = [pytest.param(None, id="other-family-selection")]
    metafunc.parametrize("case_name", selected)


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def model_artifacts(tmp_path_factory):
    """Build each selected manifest's bundle once and load the Transformers reference."""
    import torch
    from transformers import AutoImageProcessor, BeitForImageClassification

    bundles = {}

    def bundle_for(manifest):
        if manifest["name"] not in bundles:
            bundle = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=_checkpoint(manifest),
                    output_path=bundle,
                    family=manifest["family"],
                    task=manifest["task"],
                    precision=manifest["precision"],
                    quantization=manifest.get("quantization"),
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                )
            )
            bundles[manifest["name"]] = bundle
        return bundles[manifest["name"]]

    (reference_manifest,) = {
        (manifest["hf_id"], manifest["hf_revision"]): manifest for manifest in MANIFESTS
    }.values()
    checkpoint = _checkpoint(reference_manifest)
    processor = AutoImageProcessor.from_pretrained(
        checkpoint, use_fast=False, local_files_only=True
    )
    model = BeitForImageClassification.from_pretrained(
        checkpoint, use_safetensors=False, local_files_only=True
    ).eval()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(8, previous_threads))
    try:
        yield bundle_for, processor, model
    finally:
        torch.set_num_threads(previous_threads)


def _top(scores, labels):
    return [{"label": labels[i], "logit": float(scores[i])} for i in np.argsort(-scores)[:3]]


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
def test_e2e(case_name, request, tmp_path):
    import torch
    from PIL import Image

    requested = _values(request.config, "--e2e-testcase")
    if requested:
        if missing := _missing_case_names(requested, request.session.items):
            pytest.fail(f"Unrecognized E2E testcases: {', '.join(missing)}")
    if case_name is None:
        pytest.skip("selection belongs to another family")

    manifest, case = CASES[case_name]
    image_path = TEST_ROOT / case["test_image"]
    record_evidence("inputs", {"image": image_path})
    bundle_for, processor, model = request.getfixturevalue("model_artifacts")
    bundle = bundle_for(manifest)
    max_logit_error = float(case.get("max_logit_error", MAX_LOGIT_ERROR))
    with Image.open(image_path) as image, torch.inference_mode():
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        reference = model(**inputs).logits[0].numpy()

    native = subprocess.run(
        [
            os.environ["TRTMC_BINARY"],
            "classify",
            str(bundle),
            "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"],
            "--task",
            manifest["task"],
            "--image",
            str(image_path),
        ],
        check=True,
        text=True,
        capture_output=True,
        timeout=120,
    )
    record_evidence(
        "native_process", {"argv": native.args, "stdout": native.stdout, "stderr": native.stderr}
    )
    result = json.loads(native.stdout)
    labels = [model.config.id2label[index] for index in range(16)]
    assert result["score_kind"] == "logit"
    assert result["vocabulary_id"] == manifest["hf_id"]
    assert result["labels"] == labels
    scores = np.asarray(result["scores"], dtype=np.float32)
    assert scores.shape == reference.shape == (16,)
    assert np.isfinite(scores).all() and np.isfinite(reference).all()
    top, ref_top = int(scores.argmax()), int(reference.argmax())
    expected_top = labels.index(case["expected_label"])
    error = float(np.max(np.abs(scores - reference)))
    native_path, reference_path = tmp_path / "native-logits.npy", tmp_path / "reference-logits.npy"
    np.save(native_path, scores)
    np.save(reference_path, reference)
    record_evidence(
        "native",
        {
            "label": labels[top],
            "top_class": top,
            "ranked_logits": _top(scores, labels),
            "logits": scores,
        },
    )
    record_evidence(
        "reference",
        {
            "label": labels[ref_top],
            "top_class": ref_top,
            "ranked_logits": _top(reference, labels),
            "logits": reference,
        },
    )
    checks = [
        ("max_absolute_logit_error", error, "<=", max_logit_error, error <= max_logit_error),
        ("predicted_label", top, "==", ref_top, top == ref_top),
        ("expected_document_class", ref_top, "==", expected_top, ref_top == expected_top),
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": f"Transformers BEiT FP32 class logits ({case_name})",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": name.replace("_", " "),
                    "scope": "independent_reference",
                    "actual": actual,
                    "operator": operator,
                    "expected": expected,
                    "passed": passed,
                }
                for name, actual, operator, expected, passed in checks
            ],
        },
    )
    assert ref_top == expected_top, (labels[ref_top], case["expected_label"])
    assert top == ref_top
    assert error <= max_logit_error
    print(f"{case_name}: {labels[top]}, max absolute logit error {error:.7g}")
