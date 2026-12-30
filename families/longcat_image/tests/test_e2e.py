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
MANIFESTS = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((TEST_ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS)
MANIFEST_NAMES = {name: manifest["name"] for name, (manifest, _) in CASES.items()}
# One pinned cat-to-dog replay: BF16 native scored 28.38 dB against Diffusers.
# Returning the source scored 15.62 dB and had zero gain over itself.
# Quantized cases: the same replay against the unquantized build on the same GPU (B200 / B300).
CALIBRATION = {
    "longcat-image-edit-cat-to-dog": "1 pinned replay; measured 28.38 dB native and 15.62 dB unchanged-input control",
    "longcat-image-edit-fp8-cat-to-dog": (
        "1 pinned replay; FP8 measured 29.98 / 31.80 dB against the unquantized build; activation scales"
        " x0.3 measured 24.03 / 23.02 dB, x0.1 failed the Diffusers bound (12.23 / 11.83 dB)"
    ),
    "longcat-image-edit-nvfp4-cat-to-dog": (
        "1 pinned replay; NVFP4 measured 29.21 / 30.54 dB against the unquantized build; activation"
        " scales x0.3 measured 22.42 and 24.36 dB (B300, two builds), x0.1 failed the Diffusers bound (11.60 dB)"
    ),
}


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
    broad_selection = not models or FAMILY in models
    model_cases = set(CASES) if broad_selection else {
        name for name in CASES if name in models or MANIFEST_NAMES.get(name) in models
    }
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


def _model_dir(manifest):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True,
    ))


def _pixels(path):
    from PIL import Image

    with Image.open(path) as image:
        assert image.mode == "RGB"
        return np.array(image)


def _build(model, bundle, manifest, quantization):
    h, w = manifest["image_height"], manifest["image_width"]
    build(BuildRequest(model_dir=model, output_path=bundle, family=FAMILY, task=manifest["task"],
                       precision=manifest["precision"], tensor_parallel_size=manifest["tensor_parallel_size"],
                       image_height=h, image_width=w, quantization=quantization))


def _generate(binary, runtime, bundle, source, case, replay, output):
    command = [
        str(binary), "generate-image", str(bundle), "--runtime-root", str(runtime), "--image", str(source),
        "--prompt", case["prompt"], "--output", str(output), "--initial-latents-raw", str(replay),
        "--set", f"num_steps={case['num_inference_steps']}", "--set", f"guidance_scale={case['guidance_scale']}",
    ]
    subprocess.run(command, check=True, timeout=1800)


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

    manifest, case = CASES[case_name]
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    model = _model_dir(manifest)
    source = tmp_path / "model-input.png"
    shutil.copyfile(model / case["image"], source)
    h, w = manifest["image_height"], manifest["image_width"]
    assert _pixels(source).shape == (h, w, 3)
    bundle = tmp_path / manifest["bundle"]
    quantization = manifest.get("quantization")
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

    unquantized = None
    if quantization is not None:
        # The quantization error alone: the same replay through the unquantized build on this GPU.
        # Built and removed first: one bundle at a time on disk, and the case's bundle stays.
        baseline = tmp_path / "unquantized.bundle"
        _build(model, baseline, manifest, None)
        unquantized = tmp_path / "unquantized.png"
        _generate(binary, runtime, baseline, source, case, replay, unquantized)
        baseline.unlink()
    _build(model, bundle, manifest, quantization)
    native = tmp_path / "native.png"
    _generate(binary, runtime, bundle, source, case, replay, native)
    reference = tmp_path / "reference.png"
    _reference(model, source, case, reference, noise)
    native_rgb, reference_rgb = _pixels(native), _pixels(reference)
    assert native_rgb.shape == reference_rgb.shape == (h, w, 3)
    native_psnr = _psnr(native_rgb, reference_rgb)
    no_edit_psnr = _psnr(_pixels(source), reference_rgb)
    path = TEST_ROOT / "thresholds" / f"{case_name}.json"
    thresholds = json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]
    calibration = CALIBRATION[case_name]
    checks = [
        ("psnr_db", "Native vs Diffusers PSNR (dB)", native_psnr, thresholds["min_psnr_db"],
         "independent_reference"),
        ("no_edit_margin_db", "PSNR gain over returning the unchanged input (dB)",
         native_psnr - no_edit_psnr, thresholds["min_no_edit_margin_db"], "independent_reference"),
    ]
    if unquantized is not None:
        checks.append(("unquantized_psnr_db", "Native vs the unquantized native build PSNR (dB)",
                       _psnr(native_rgb, _pixels(unquantized)), thresholds["min_unquantized_psnr_db"], "contract"))
        record_evidence("unquantized", {"image": unquantized})
    record_evidence("native", {"image": native})
    record_evidence("reference", {"image": reference, "implementation": "Diffusers LongCatImageEditPipeline"})
    record_evidence("reference_comparison", {
        "label": "Image edit from the same source and replay", "calibration": calibration,
        "scope": "independent_reference", "enforced": True, "native": native, "reference": reference,
        "checks": [
            {"name": name, "label": label, "scope": scope,
             "actual": actual, "operator": ">=", "expected": threshold, "passed": actual >= threshold}
            for name, label, actual, threshold, scope in checks
        ],
    })
    for _, label, actual, threshold, _ in checks:
        assert actual >= threshold, f"{label}: {actual:.3f} < {threshold:.3f} ({calibration})"
