# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native SDK image task with the Transformers Swin2SR checkpoint."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tensorrt_model_connect.build import BuildRequest, build
from tools.e2e_evidence import record_evidence

TEST_ROOT = Path(__file__).resolve().parent
FAMILY = "swin2sr"
# CLI PNG rounding can move otherwise equivalent FP32 pixels by one 8-bit count.
# Bound isolated rounding and reject drift across the image with a separate MSE limit.
# A case may set its own bounds ("max_sample_error", "sample_mse"); these are the FP32
# defaults.
MAX_SAMPLE_ERROR = 2
MAX_SAMPLE_MSE = 0.1


def _manifests():
    for path in sorted((TEST_ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        for case in manifest["testcases"]:
            yield manifest, case


def _case_index():
    cases = {}
    for manifest, case in _manifests():
        name = case["name"]
        assert name not in cases, f"duplicate Swin2SR E2E case {name}"
        cases[name] = (manifest, case)
    return cases


CASES = _case_index()


def _filters(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in str(value).split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _filters(config, "--e2e-model")
    testcases = _filters(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    unknown = {
        name for name in models | testcases if name.startswith(f"{FAMILY}-") and name not in CASES
    }
    if unknown:
        raise pytest.UsageError(f"unknown Swin2SR E2E case: {', '.join(sorted(unknown))}")
    params = []
    for name, (manifest, _) in CASES.items():
        if models and not models.intersection({FAMILY, manifest["name"], name}):
            continue
        if testcases and name not in testcases:
            continue
        param_marks = [] if models or testcases else [pytest.mark.skip(reason="select an E2E case")]
        params.append(pytest.param(name, id=name, marks=param_marks))
    if not params and (FAMILY in models or testcases.intersection(CASES)):
        raise pytest.UsageError("the explicit Swin2SR E2E selectors do not select a case")
    metafunc.parametrize("case_name", params)


def _reference(snapshot: Path, image_path: Path, output: Path, height: int, width: int) -> None:
    import torch
    from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor

    processor = Swin2SRImageProcessor.from_pretrained(snapshot, local_files_only=True)
    model = Swin2SRForImageSuperResolution.from_pretrained(snapshot, local_files_only=True).eval()
    with Image.open(image_path) as image, torch.inference_mode():
        inputs = processor(image.convert("RGB"), return_tensors="pt")
        pixels = model(**inputs).reconstruction[0, :, :height, :width]
    assert torch.isfinite(pixels).all()
    array = pixels.clamp(0, 1).permute(1, 2, 0).numpy()
    Image.fromarray(np.floor(array * 255.0 + 0.5).astype(np.uint8)).save(output)


def _rgb_samples(path: Path, height: int, width: int) -> np.ndarray:
    with Image.open(path) as image:
        assert image.mode == "RGB"
        assert image.size == (width, height)
        return np.asarray(image, dtype=np.float64)


def _record_parity(
    native: Path, reference: Path, height: int, width: int, max_error: float, max_mse: float
) -> None:
    record_evidence("native", {"image": native})
    record_evidence("reference", {"image": reference})
    delta = _rgb_samples(native, height, width) - _rgb_samples(reference, height, width)
    record_evidence("thresholds", {"rgb_samples_compared": int(delta.size)})
    scope = "independent_reference"
    checks = [
        {
            "name": name,
            "label": label,
            "scope": scope,
            "actual": actual,
            "operator": "<=",
            "expected": limit,
            "passed": actual <= limit,
        }
        for name, label, actual, limit in (
            (
                "max_sample_error",
                "Max RGB sample error",
                float(np.max(np.abs(delta))),
                max_error,
            ),
            (
                "sample_mse",
                "Mean squared RGB sample error",
                float(np.mean(delta * delta)),
                max_mse,
            ),
        )
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Swin2SR RGB reconstruction",
            "scope": scope,
            "enforced": True,
            "native": native,
            "reference": reference,
            "checks": checks,
        },
    )
    print(
        "Swin2SR RGB parity: "
        + ", ".join(f"{check['name']} {check['actual']:.4g}" for check in checks)
    )
    assert all(check["passed"] for check in checks), checks


@pytest.mark.trt
def test_e2e(case_name, tmp_path):
    from huggingface_hub import snapshot_download

    manifest, case = CASES[case_name]

    snapshot = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )
    height, width = manifest["image_height"], manifest["image_width"]
    image = TEST_ROOT / case["test_image"]
    with Image.open(image) as source:
        assert source.size == (width, height)
    record_evidence("inputs", {"image": image})

    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=snapshot,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            image_height=height,
            image_width=width,
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    native = tmp_path / "native.png"
    command = [
        os.environ["TRTMC_BINARY"],
        "generate-image",
        str(bundle),
        "--runtime-root",
        os.environ["TRTMC_RUNTIME_ROOT"],
        "--task",
        manifest["task"],
        "--image",
        str(image),
        "--prompt",
        "",
        "--output",
        str(native),
    ]
    subprocess.run(command, check=True, timeout=600)

    reference = tmp_path / "reference.png"
    _reference(snapshot, image, reference, height * 2, width * 2)
    _record_parity(
        native,
        reference,
        height * 2,
        width * 2,
        case.get("max_sample_error", MAX_SAMPLE_ERROR),
        case.get("sample_mse", MAX_SAMPLE_MSE),
    )
