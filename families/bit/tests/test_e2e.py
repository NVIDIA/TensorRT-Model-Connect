# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline parity through the public build and native classification paths."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests" / "bit-50.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
ELSEWHERE = "bit-selected-elsewhere"
# One Chelsea image on a Blackwell GPU with TensorRT 11.4: the FP32 engine
# differed from Transformers by 5.73e-6 at most. Using the convolution
# class's default weight-standardization epsilon (1e-6) produced 1.74e-2.
MAX_LOGIT_ERROR = 1e-3


def _names(values):
    return {name.strip() for value in values for name in value.split(",") if name.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _names(config.getoption("--e2e-model") or [])
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models |= _names(
            line
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        )
    filters = _names(config.getoption("--e2e-testcase") or [])
    owns_model = bool(models.intersection({MANIFEST["family"], MANIFEST["name"], *CASES}))
    selected = [
        name for name in CASES if (not models or owns_model) and (not filters or name in filters)
    ]
    if owns_model and not selected:
        raise pytest.UsageError("BiT E2E selectors match no BiT case")
    if not models and filters and not selected:
        selected = [ELSEWHERE]
    if not models and not filters:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="Explicit E2E selector required"))
            for name in selected
        ]
    metafunc.parametrize("case_name", selected)


def _check_selection(case_name, request):
    if request.config.getoption("--e2e-model") or request.config.getoption("--e2e-models-file"):
        return
    selected = _names(request.config.getoption("--e2e-testcase") or [])
    collected = {
        item.callspec.params.get("case_name")
        for item in request.session.items
        if hasattr(item, "callspec")
        and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
    }
    if missing := selected - collected:
        pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name == ELSEWHERE:
        pytest.skip("The selection belongs to another collected family")


def _required_path(name: str) -> Path:
    value = os.environ.get(name)
    assert value, f"selected BiT E2E requires {name}"
    path = Path(value)
    assert path.exists(), f"selected BiT E2E {name} does not exist: {path}"
    return path.resolve()


def _run_json(binary: Path, runtime: Path, bundle: Path, image: Path) -> dict:
    command = [
        str(binary),
        "classify",
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--task",
        MANIFEST["task"],
        "--image",
        str(image),
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime), env.get("LD_LIBRARY_PATH")) if value
    )
    result = subprocess.run(
        command,
        check=True,
        text=True,
        capture_output=True,
        env=env,
        timeout=300,
    )
    payloads = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, f"expected one classification result: {result.stdout}"
    return payloads[0]


def reference_output(model_dir: Path, image_path: Path) -> tuple[np.ndarray, list[str]]:
    import torch
    from PIL import Image
    from transformers import BitForImageClassification, BitImageProcessor

    processor = BitImageProcessor.from_pretrained(model_dir, local_files_only=True)
    with Image.open(image_path) as image:
        pixels = processor(images=image.convert("RGB"), return_tensors="pt")["pixel_values"]
    model = BitForImageClassification.from_pretrained(
        model_dir,
        dtype=torch.float32,
        use_safetensors=False,
        local_files_only=True,
    ).eval()
    with torch.inference_mode():
        logits = model(pixel_values=pixels).logits[0].cpu().numpy()
    return logits, [model.config.id2label[i] for i in range(logits.size)]


def _compare(native, reference, native_labels, reference_labels, tmp_path):
    assert native.shape == reference.shape == (1000,)
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    assert native_labels == reference_labels
    native_top = int(native.argmax())
    reference_top = int(reference.argmax())
    difference = float(np.max(np.abs(native - reference)))

    native_path = tmp_path / "native.npy"
    reference_path = tmp_path / "reference.npy"
    np.save(native_path, native)
    np.save(reference_path, reference)
    record_evidence(
        "native",
        {
            "top_class": native_labels[native_top],
            "class_id": native_top,
            "logits": native,
        },
    )
    record_evidence(
        "reference",
        {
            "top_class": reference_labels[reference_top],
            "class_id": reference_top,
            "logits": reference,
        },
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Transformers BiT-50 FP32 logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "top_class",
                    "label": "Top class ID",
                    "scope": "independent_reference",
                    "actual": native_top,
                    "operator": "==",
                    "expected": reference_top,
                    "passed": native_top == reference_top,
                },
                {
                    "name": "max_abs_logit_difference",
                    "label": "Maximum absolute logit error",
                    "scope": "independent_reference",
                    "actual": difference,
                    "operator": "<=",
                    "expected": MAX_LOGIT_ERROR,
                    "passed": difference <= MAX_LOGIT_ERROR,
                },
            ],
        },
    )
    assert native_top == reference_top
    assert difference <= MAX_LOGIT_ERROR
    print(
        f"BiT-50: {reference_labels[reference_top]} ({reference_top}), max logit error {difference:.3g}"
    )


def test_classification_e2e(case_name, request, tmp_path):
    _check_selection(case_name, request)
    from huggingface_hub import snapshot_download

    binary = _required_path("TRTMC_BINARY")
    runtime = _required_path("TRTMC_RUNTIME_ROOT")
    model = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    image = ROOT / CASES[case_name]["test_image"]
    assert image.is_file(), f"missing BiT E2E input: {image}"
    record_evidence("inputs", {"image": image})
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=model,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    with evidence_stage("native"):
        result = _run_json(binary, runtime, bundle, image)
    mark_loaded()
    with evidence_stage("reference"):
        reference, reference_labels = reference_output(model, image)
    assert int(reference.argmax()) == CASES[case_name]["expected_class"]
    assert result["score_kind"] == "logit"
    _compare(
        np.asarray(result["scores"], dtype=np.float32),
        reference,
        result["labels"],
        reference_labels,
        tmp_path,
    )
