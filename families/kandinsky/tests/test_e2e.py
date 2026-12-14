# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and compare the native request with the official Kandinsky 2.1 pipeline."""

import json
import math
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import record_evidence

from .conftest import selection


MANIFEST = json.loads(
    (Path(__file__).parent / "manifests/kandinsky-2-1.json").read_text(encoding="utf-8")
)
FAMILY = "kandinsky"
# On one Blackwell GPU at FP32, the 77-token red apple case measured 61.12 dB.
# The 512-token run of that case measured 16.39 dB.
MIN_PSNR_DB = 35.0


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = selection(metafunc.config)
    selected = []
    for item in MANIFEST["testcases"]:
        name = item["name"]
        if models and not {FAMILY, MANIFEST["name"], name}.intersection(models):
            continue
        if cases and name not in cases:
            continue
        marks = () if models or cases else pytest.mark.skip(reason="requires an explicit E2E selector")
        selected.append(pytest.param(name, id=name, marks=marks))
    owned = {FAMILY, MANIFEST["name"], *(item["name"] for item in MANIFEST["testcases"])}
    if not selected and owned & models:
        raise pytest.UsageError("No Kandinsky E2E testcase matches the requested selection")
    metafunc.parametrize("case_name", selected)


def _required_path(name):
    value = os.environ.get(name)
    assert value, f"Kandinsky E2E requires {name}"
    path = Path(value)
    assert path.exists(), f"Kandinsky E2E cannot find {name}: {path}"
    return path


def test_e2e(case_name, tmp_path, monkeypatch):
    import numpy as np
    from huggingface_hub import snapshot_download
    from PIL import Image

    from families.kandinsky.checkpoint import PRIOR_REPO_ID, PRIOR_REVISION, resolve_prior
    from families.kandinsky.tests.reference import generate_reference
    from families.kandinsky.tests.tokenizer_parity import compare_tokenizers
    from tensorrt_model_connect import BuildRequest, build

    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    model_dir = Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True))
    assert MANIFEST["hf_dependencies"] == [{"repo_id": PRIOR_REPO_ID, "revision": PRIOR_REVISION}]
    prior = resolve_prior()
    probes = compare_tokenizers(native_build / "kandinsky_tokenizer_probe", model_dir, prior, tmp_path)
    record_evidence("tokenizer", {"exact_match_cases": probes})
    # The cases share one build profile and can reuse its bundle within a worker.
    bundle = tmp_path.parent / MANIFEST["bundle"]
    height, width = MANIFEST["image_height"], MANIFEST["image_width"]
    record_evidence("inputs", {
        "prompt": case["prompt"], "negative_prompt": case.get("negative_prompt"), "seed": case["seed"],
        "steps": case["num_inference_steps"], "height": height, "width": width,
        "guidance_scale": case["guidance_scale"], "prior_steps": 25, "prior_guidance_scale": 4.0,
    })
    if not bundle.exists():
        build(BuildRequest(
            model_dir=model_dir, output_path=bundle, family=FAMILY, task=MANIFEST["task"],
            precision=MANIFEST["precision"], image_height=height, image_width=width,
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        ))

    native_path = tmp_path / "native.png"
    command = [
        str(binary), "generate-image", str(bundle), "--runtime-root", str(runtime_root),
        "--prompt", case["prompt"], "--output", str(native_path),
        "--set", f"seed={case['seed']}", "--set", f"num_steps={case['num_inference_steps']}",
        "--set", f"guidance_scale={case['guidance_scale']}",
    ]
    if "negative_prompt" in case:
        command += ["--set", f"negative_prompt={case['negative_prompt']}"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    record_evidence("native", {"image": native_path, "stdout": result.stdout, "stderr": result.stderr})
    assert result.returncode == 0, result.stderr
    with Image.open(native_path) as png:
        assert png.mode == "RGB"
        native = np.asarray(png).copy()

    reference = generate_reference(model_dir, prior, MANIFEST, case, monkeypatch)
    assert reference.shape == (height, width, 3)
    assert native.shape == reference.shape
    assert np.isfinite(reference).all()
    reference = np.rint(np.clip(reference, 0, 1) * 255).astype(np.uint8)
    reference_path = tmp_path / "reference.png"
    Image.fromarray(reference).save(reference_path)
    record_evidence("reference", {"image": reference_path, "implementation": "Diffusers Kandinsky 2.1"})
    mse = float(np.mean((native.astype(np.float64) - reference) ** 2))
    psnr = -10.0 * math.log10(max(mse / (255**2), 1e-12))
    record_evidence("reference_comparison", {
        "label": "Generated image", "scope": "independent_reference", "enforced": True,
        "native": native_path, "reference": reference_path,
        "checks": [{"name": "psnr_db", "label": "PSNR (dB)", "scope": "independent_reference",
                    "actual": psnr, "operator": ">=", "expected": MIN_PSNR_DB,
                    "passed": psnr >= MIN_PSNR_DB}],
    })
    assert psnr >= MIN_PSNR_DB
    for language in ("c", "cpp"):
        sdk = subprocess.run(
            [str(native_build / f"test_kandinsky_sdk_{language}"), str(bundle), str(runtime_root)],
            capture_output=True, text=True, timeout=600, check=False,
        )
        record_evidence(f"sdk_{language}", {"stdout": sdk.stdout, "stderr": sdk.stderr})
        assert sdk.returncode == 0, sdk.stderr
