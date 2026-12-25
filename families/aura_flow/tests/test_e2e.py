# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full AuraFlow v0.3 comparison (FP32 and BF16) using one prompt and one initial noise tensor."""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.e2e_evidence import record_evidence

FAMILY = "aura_flow"
ROOT = Path(__file__).parent
CASES = tuple(sorted(path.stem for path in (ROOT / "manifests").glob("*.json")))


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_selectors = {
        value.strip()
        for argument in (metafunc.config.getoption("--e2e-model") or [])
        for value in argument.split(",")
        if value.strip()
    }
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_selectors.update(
            value.strip() for value in Path(models_file).read_text(encoding="utf-8").splitlines()
            if value.strip() and not value.lstrip().startswith("#")
        )
    case_selectors = {
        value.strip()
        for argument in (metafunc.config.getoption("--e2e-testcase") or [])
        for value in argument.split(",")
        if value.strip()
    }
    known_cases = set(CASES)
    owns_model_selection = bool(({FAMILY} | known_cases) & model_selectors)
    family_only = all(
        Path(argument.split("::", 1)[0]).resolve().is_relative_to(ROOT.parent.resolve())
        for argument in metafunc.config.args
    )
    if case_selectors and not (case_selectors & known_cases) and (
        owns_model_selection or (not model_selectors and metafunc.config.args and family_only)
    ):
        raise pytest.UsageError("the selected aura_flow testcase does not exist")
    enabled = bool(model_selectors or case_selectors)
    if not enabled:
        params = [
            pytest.param(case, marks=pytest.mark.skip(reason="requires an explicit E2E selector"))
            for case in CASES
        ]
        ids = list(CASES)
    else:
        selected = [
            case for case in CASES
            if (not model_selectors or bool({FAMILY, case} & model_selectors))
            and (not case_selectors or case in case_selectors)
        ]
        params = selected
        ids = selected
    metafunc.parametrize("case_name", params, ids=ids)


def _reference(model, case, latents_path, shape, precision):
    import torch
    from diffusers import AuraFlowPipeline

    from families.aura_flow.tests.reference import load_text_encoder

    # Re-read the exact raw file the native CLI consumed.
    noise = np.fromfile(latents_path, dtype="<f4").reshape(shape)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    original_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    original_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    pipeline = None
    try:
        if precision == "fp32":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        text_encoder = load_text_encoder(model / "text_encoder").to(dtype=dtype)
        pipeline = AuraFlowPipeline.from_pretrained(
            model, torch_dtype=dtype, local_files_only=True, use_safetensors=True,
            text_encoder=text_encoder,
        ).to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        with torch.inference_mode():
            output = pipeline(
                prompt=case["prompt"],
                negative_prompt=case["negative_prompt"],
                height=shape[2] * 8,
                width=shape[3] * 8,
                num_inference_steps=case["num_inference_steps"],
                guidance_scale=case["guidance_scale"],
                latents=torch.from_numpy(noise).to(device="cuda", dtype=dtype),
                output_type="np",
            ).images[0]
        assert np.isfinite(output).all()
        return (np.clip(output, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    finally:
        del pipeline
        torch.backends.cuda.matmul.allow_tf32 = original_matmul_tf32
        torch.backends.cudnn.allow_tf32 = original_cudnn_tf32
        torch.cuda.empty_cache()


def _psnr(actual, expected):
    mse = float(np.mean(np.square(actual.astype(np.float64) - expected.astype(np.float64))))
    return 99.0 if mse == 0.0 else 10.0 * math.log10(255.0**2 / mse)


@pytest.mark.gpu
def test_checkpoint_e2e(case_name, tmp_path):
    from huggingface_hub import snapshot_download
    from PIL import Image

    from tensorrt_model_connect.build import BuildRequest, build

    manifest = json.loads((ROOT / "manifests" / f"{case_name}.json").read_text(encoding="utf-8"))
    (case,) = manifest["testcases"]
    height, width = manifest["image_height"], manifest["image_width"]
    model = Path(snapshot_download(
        repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True,
    ))
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", str(runtime)))
    bundle = tmp_path / manifest["bundle"]
    quantization = manifest.get("quantization")

    def build_bundle(path, quantization):
        build(BuildRequest(
            model_dir=model, output_path=path, family=FAMILY, task=manifest["task"],
            precision=manifest["precision"], image_height=height, image_width=width,
            tensor_parallel_size=manifest["tensor_parallel_size"], quantization=quantization,
        ))

    build_bundle(bundle, quantization)

    shape = (1, 4, height // 8, width // 8)
    latents_path = tmp_path / "latents.f32"
    np.random.default_rng(case["seed"]).standard_normal(shape, dtype=np.float32).astype("<f4").tofile(latents_path)
    record_evidence("inputs", {
        **case, "latents_file": str(latents_path), "initial_latents": np.fromfile(latents_path, dtype="<f4").reshape(shape),
        "height": height, "width": width,
    })
    native_path, reference_path = tmp_path / "native.png", tmp_path / "reference.png"

    def generate(path, output):
        command = [
            str(binary), "generate-image", str(path), "--runtime-root", str(runtime),
            "--prompt", case["prompt"], "--output", str(output), "--initial-latents-raw", str(latents_path),
            "--set", f"negative_prompt={case['negative_prompt']}",
            "--set", f"num_steps={case['num_inference_steps']}",
            "--set", f"guidance_scale={case['guidance_scale']}",
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=1800)
        assert result.returncode == 0, result.stderr
        with Image.open(output) as image_file:
            return np.asarray(image_file.convert("RGB"))

    native = generate(bundle, native_path)
    record_evidence("native", {"image": native_path})
    unquantized_psnr = None
    if quantization is not None:
        # The quantization error alone: the same replay through the unquantized build on this GPU.
        baseline, baseline_path = tmp_path / "unquantized.bundle", tmp_path / "unquantized.png"
        build_bundle(baseline, None)
        unquantized_psnr = _psnr(native, generate(baseline, baseline_path))
        baseline.unlink()
        record_evidence("unquantized", {"image": baseline_path})
    reference = _reference(model, case, latents_path, shape, manifest["precision"])
    Image.fromarray(reference).save(reference_path)
    record_evidence("reference", {"image": reference_path})
    assert native.shape == reference.shape == (height, width, 3)

    limits = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text(encoding="utf-8"))["threshold_overrides"]
    minimum = limits["min_psnr_db"]
    # Compare every RGB channel across the complete 768 x 768 image.
    psnr = _psnr(native, reference)
    checks = [("psnr", "RGB PSNR (dB)", psnr, minimum, "independent_reference")]
    if unquantized_psnr is not None:
        checks.append((
            "unquantized_psnr", f"RGB PSNR against the unquantized {manifest['precision']} build on this GPU (dB)",
            unquantized_psnr, limits["min_unquantized_psnr_db"], "contract",
        ))
    label = f"AuraFlow v0.3 text-to-image ({manifest['precision']}"
    label += f", {quantization})" if quantization else ")"
    record_evidence("reference_comparison", {
        "label": label,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            {"name": name, "label": text, "scope": scope,
             "actual": actual, "operator": ">=", "expected": expected, "passed": actual >= expected}
            for name, text, actual, expected, scope in checks
        ],
    })
    for _, text, actual, expected, _ in checks:
        assert actual >= expected, f"{text}: {actual:.3f} is below {expected:.1f}"

    swapped_psnr = _psnr(native[..., ::-1], reference)
    record_evidence("negative_control", {
        "name": "RGB channel swap",
        "rgb_samples": native.size,
        "healthy_psnr_db": psnr,
        "psnr_db": swapped_psnr,
        "min_psnr_db": minimum,
    })
    assert swapped_psnr < minimum, "RGB channel swap must fail the reference criterion"

    for language in ("c", "cpp"):
        consumer = native_build / f"test_aura_flow_sdk_{language}"
        command = [str(consumer), str(bundle), str(runtime), case["prompt"], str(height), str(width)]
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=600)
        record_evidence(f"sdk_{language}", {"stdout": completed.stdout, "stderr": completed.stderr[-2000:]})
        assert completed.returncode == 0, (language, completed.stdout, completed.stderr)
