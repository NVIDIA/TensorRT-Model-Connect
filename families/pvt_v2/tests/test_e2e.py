# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native classification to the pinned Transformers checkpoint."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from PIL import Image

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

_TEST_ROOT = Path(__file__).parent
_CASES = {}
for path in sorted((_TEST_ROOT / "manifests").glob("*.json")):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for case in manifest["testcases"]:
        _CASES[case["name"]] = manifest, case


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = {name for option in config.getoption("--e2e-model") for name in option.split(",")}
    if models_file := config.getoption("--e2e-models-file"):
        models.update(Path(models_file).read_text(encoding="utf-8").splitlines())
    cases = {name for option in config.getoption("--e2e-testcase") for name in option.split(",")}
    parameters = []
    for name, (manifest, _) in _CASES.items():
        if models and not models.intersection({manifest["family"], manifest["name"], name}):
            continue
        if cases and name not in cases:
            continue
        marks = [] if models or cases else [pytest.mark.skip(reason="select PVTv2 E2E explicitly")]
        parameters.append(pytest.param(name, marks=marks))
    own_models = {value for name, (manifest, _) in _CASES.items()
                  for value in (name, manifest["family"], manifest["name"])}
    if not parameters and (models.intersection(own_models) or any(name.startswith("pvt-v2-b0-") for name in cases)):
        raise pytest.UsageError("The PVTv2-B0 selectors matched no E2E case")
    if not parameters and cases and not models:
        parameters.append(pytest.param(None, id="other-family-selection"))
    metafunc.parametrize("case_name", parameters)


def _official_reference(root, image_path):
    import torch
    from transformers import PvtImageProcessor, PvtV2ForImageClassification

    processor = PvtImageProcessor.from_pretrained(root, local_files_only=True, backend="pil")
    model, loading_info = PvtV2ForImageClassification.from_pretrained(
        root, dtype=torch.float32, local_files_only=True, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
        assert not loading_info[key], loading_info[key]
    model.eval()
    with Image.open(image_path) as image, torch.inference_mode():
        logits = model(**processor(images=image, return_tensors="pt")).logits[0]
    return {
        "logits": logits.numpy(),
        "top_class": int(logits.argmax()),
        "top_score": float(logits.softmax(dim=-1).max()),
        "labels": [model.config.id2label[index] for index in range(len(logits))],
    }


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="bf16")
def test_e2e(case_name, request, tmp_path):
    from huggingface_hub import snapshot_download

    requested = {name for option in request.config.getoption("--e2e-testcase") for name in option.split(",")}
    if requested:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if getattr(item, "originalname", None) and item.originalname.endswith("e2e") and hasattr(item, "callspec")
        }
        if missing := requested - collected:
            pytest.fail(f"Unrecognized E2E testcases: {', '.join(sorted(missing))}")
    if case_name is None:
        pytest.skip("selection belongs to another family")
    manifest, case = _CASES[case_name]
    assert case["reference_precision"] == "fp32"
    root = Path(snapshot_download(
        manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True,
    ))
    input_path = tmp_path / "vehicle.png"
    with Image.open(_TEST_ROOT / case["test_image"]) as source:
        source.convert("RGB").save(input_path)
    record_evidence("inputs", {"image": input_path})
    record_evidence("checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]})
    with evidence_stage("reference"):
        reference = _official_reference(root, input_path)
        record_evidence("reference", reference)

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            root, bundle, manifest["family"], manifest["task"], manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
        ))
    with evidence_stage("native"):
        invocation = [
            os.environ["TRTMC_BINARY"], "classify", str(bundle),
            "--runtime-root", os.environ["TRTMC_RUNTIME_ROOT"],
            "--task", manifest["task"], "--image", str(input_path),
        ]
        record_evidence("commands", {"argv": invocation})
        run = subprocess.run(invocation, capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stderr
        result = json.loads(run.stdout)
        scores = np.asarray(result["scores"], dtype=np.float32)
        assert scores.shape == (1000,) and np.isfinite(scores).all()
        top = int(scores.argmax())
        native = {
            "logits": scores,
            "top_class": top,
            "top_score": float(1 / np.exp(scores.astype(np.float64) - scores[top]).sum()),
        }
        assert result["labels"] == reference["labels"]
        assert result["vocabulary_id"] == manifest["hf_id"]
        assert result["score_kind"] == "logit"
        assert result["top_class"] == top
        record_evidence("native", native)
    with evidence_stage("compare"):
        assert native["top_class"] == case["expected_class"]
        assert reference["top_class"] == case["expected_class"]
        # One vehicle image on Transformers 5.2 CPU: emulated FP16/BF16 projections
        # move logits by 0.00328/0.01995. The wrong bicubic resize moves them by 0.463.
        np.testing.assert_allclose(native["logits"], reference["logits"], rtol=0, atol=case["max_logits_abs_error"])
        assert native["top_class"] == reference["top_class"]
        probability_error = abs(native["top_score"] - reference["top_score"])
        assert probability_error <= case["max_probability_abs_error"]
        native_path = tmp_path / "native-logits.npy"
        reference_path = tmp_path / "reference-logits.npy"
        np.save(native_path, native["logits"])
        np.save(reference_path, reference["logits"])
        logits_error = float(np.max(np.abs(native["logits"] - reference["logits"])))
        scope = "independent_reference"
        record_evidence("reference_comparison", {
            "label": "Vehicle classification",
            "scope": scope,
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {"name": name, "label": label, "scope": scope, "actual": value,
                 "operator": op, "expected": expected, "passed": passed}
                for name, label, value, op, expected, passed in (
                    ("top_class", "Top class", native["top_class"], "==", reference["top_class"],
                     native["top_class"] == reference["top_class"]),
                    ("max_logits_abs_error", "Maximum absolute logit error", logits_error, "<=",
                     case["max_logits_abs_error"], logits_error <= case["max_logits_abs_error"]),
                    ("probability_abs_error", "Absolute probability error", probability_error, "<=",
                     case["max_probability_abs_error"], probability_error <= case["max_probability_abs_error"]),
                )
            ],
        })
