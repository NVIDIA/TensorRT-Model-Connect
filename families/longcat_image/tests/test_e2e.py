# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public image-editing Task compared with the pinned Diffusers pipeline."""

import json
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant


FAMILY = "longcat_image"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((TEST_ROOT / "manifests/longcat-image-edit.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _terms(config, name):
    return {value.strip() for row in config.getoption(name) or [] for value in row.split(",") if value.strip()}


def _require_selection(case_name, request):
    models = _terms(request.config, "--e2e-model")
    path = request.config.getoption("--e2e-models-file")
    if path:
        models.update(line for raw in Path(path).read_text(encoding="utf-8").splitlines()
                      if (line := raw.strip()) and not line.startswith("#"))
    cases = _terms(request.config, "--e2e-testcase")
    if not models and not cases:
        pytest.skip("direct E2E requires an explicit selector")
    broad_selection = not models or bool(models & {FAMILY, MANIFEST["name"]})
    model_cases = set(CASES) if broad_selection else models & CASES.keys()
    if models and not model_cases:
        pytest.skip("not selected")
    if cases:
        if models and not (cases & model_cases):
            pytest.fail(f"no LongCat testcase matches {sorted(cases)}")
        known = {
            item.callspec.params.get("case_name") for item in request.session.items
            if hasattr(item, "callspec") and item.name.startswith("test_")
            and "e2e" in item.name.partition("[")[0]
        }
        if missing := cases - known:
            pytest.fail(f"no collected E2E testcase matches {sorted(missing)}")
    if cases and case_name not in cases:
        pytest.skip("not selected")
    if case_name not in model_cases:
        pytest.skip("not selected")


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True,
    ))


def _pixels(path):
    from PIL import Image

    with Image.open(path) as image:
        assert image.mode == "RGB"
        return np.array(image)


def _psnr(actual, expected):
    assert actual.shape == expected.shape
    mse = np.mean((actual.astype(np.float64) - expected.astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def _reference(model, image, case, output, noise):
    import torch
    from PIL import Image
    from diffusers import LongCatImageEditPipeline

    pipe = LongCatImageEditPipeline.from_pretrained(model, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    with Image.open(image) as opened, torch.inference_mode():
        result = pipe(
            image=opened.convert("RGB"), prompt=case["prompt"], negative_prompt="",
            latents=torch.from_numpy(noise).to("cuda"), num_inference_steps=case["num_inference_steps"],
            guidance_scale=case["guidance_scale"],
        ).images[0]
        result.save(output)


@pytest.mark.parametrize("case_name", sorted(CASES))
@covers_variant(precision="bf16")
@pytest.mark.gpu
def test_e2e(case_name, request, tmp_path):
    _require_selection(case_name, request)
    import torch

    case = CASES[case_name]
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    model = _model_dir()
    source = tmp_path / "model-input.png"
    shutil.copyfile(model / case["image"], source)
    h, w = MANIFEST["image_height"], MANIFEST["image_width"]
    assert _pixels(source).shape == (h, w, 3)
    bundle = tmp_path / MANIFEST["bundle"]
    build(BuildRequest(model_dir=model, output_path=bundle, family=FAMILY, task=MANIFEST["task"],
                       precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                       image_height=h, image_width=w))
    generator = torch.Generator("cpu").manual_seed(case["seed"])
    # Identical packed replay values reach the TensorRT Task and Diffusers.
    noise = torch.randn((1, (h // 16) * (w // 16), 64), generator=generator, dtype=torch.bfloat16).float().numpy()
    replay = tmp_path / "initial-latents.f32"
    noise.astype("<f4").tofile(replay)
    record_evidence("inputs", {
        "image": source, "prompt": case["prompt"], "negative_prompt": "",
        "initial_latents": replay, "initial_latents_shape": list(noise.shape),
        "initial_latents_dtype": "little-endian float32",
        "guidance_scale": case["guidance_scale"], "steps": case["num_inference_steps"],
    })

    native = tmp_path / "native.png"
    command = [
        str(binary), "generate-image", str(bundle), "--runtime-root", str(runtime), "--image", str(source),
        "--prompt", case["prompt"], "--output", str(native), "--initial-latents-raw", str(replay),
        "--set", f"num_steps={case['num_inference_steps']}", "--set", f"guidance_scale={case['guidance_scale']}",
    ]
    subprocess.run(command, check=True, timeout=1800)
    reference = tmp_path / "reference.png"
    _reference(model, source, case, reference, noise)
    native_rgb, reference_rgb = _pixels(native), _pixels(reference)
    assert native_rgb.shape == reference_rgb.shape == (h, w, 3)
    native_psnr = _psnr(native_rgb, reference_rgb)
    no_edit_psnr = _psnr(_pixels(source), reference_rgb)
    path = TEST_ROOT / "thresholds" / f"{case_name}.json"
    thresholds = json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]
    # One pinned cat-to-dog replay: native scored 28.38 dB against Diffusers.
    # Returning the source scored 15.62 dB and had zero gain over itself.
    calibration = "1 pinned replay; measured 28.38 dB native and 15.62 dB unchanged-input control"
    checks = [
        ("psnr_db", "Native vs Diffusers PSNR (dB)", native_psnr, thresholds["min_psnr_db"]),
        ("no_edit_margin_db", "PSNR gain over returning the unchanged input (dB)",
         native_psnr - no_edit_psnr, thresholds["min_no_edit_margin_db"]),
    ]
    record_evidence("native", {"image": native})
    record_evidence("reference", {"image": reference, "implementation": "Diffusers LongCatImageEditPipeline"})
    record_evidence("reference_comparison", {
        "label": "Image edit from the same source and replay", "calibration": calibration,
        "scope": "independent_reference", "enforced": True, "native": native, "reference": reference,
        "checks": [
            {"name": name, "label": label, "scope": "independent_reference",
             "actual": actual, "operator": ">=", "expected": threshold, "passed": actual >= threshold}
            for name, label, actual, threshold in checks
        ],
    })
    for _, label, actual, threshold in checks:
        assert actual >= threshold, f"{label}: {actual:.3f} < {threshold:.3f} ({calibration})"
