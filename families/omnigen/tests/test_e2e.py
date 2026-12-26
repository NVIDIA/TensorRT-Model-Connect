# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public image-editing Task compared with the pinned Diffusers pipeline."""

import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant


FAMILY = "omnigen"
TEST_ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((TEST_ROOT / "manifests").glob("*.json"))
}
CASES = {case["name"]: case for manifest in MANIFESTS.values() for case in manifest["testcases"]}
CASE_MANIFESTS = {case["name"]: manifest for manifest in MANIFESTS.values() for case in manifest["testcases"]}
assert len(CASES) == sum(len(manifest["testcases"]) for manifest in MANIFESTS.values())
# One pinned 512×512 replay on NVIDIA Blackwell per case; the unchanged-source control is 16.10 dB.
CALIBRATION = {
    "omnigen-v1-edit-apple": "One pinned replay: 33.95 dB native and 16.10 dB unchanged-source control",
    "omnigen-v1-edit-fp8-apple": (
        "One pinned FP8 replay: 33.43 dB native, 24.43 dB with every activation scale x0.3 "
        "and 16.10 dB unchanged-source control"
    ),
}
assert set(CALIBRATION) == set(CASES)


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
    if not models or FAMILY in models:
        model_cases = set(CASES)
    else:
        model_cases = {
            name for name, manifest in CASE_MANIFESTS.items() if models & {manifest["name"], name}
        }
    if models and not model_cases:
        pytest.skip("not selected")
    if cases:
        if models and not (cases & model_cases):
            pytest.fail(f"no OmniGen testcase matches {sorted(cases)}")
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


def _psnr(actual, expected):
    assert actual.shape == expected.shape
    mse = np.mean((actual.astype(np.float64) - expected.astype(np.float64)) ** 2)
    return 100.0 if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def _make_input(path, height, width):
    from PIL import Image, ImageDraw

    # Draw at double resolution for clean edges, then use the saved RGB PNG
    # as the common source for the CLI, reference pipeline and evidence.
    image = Image.new("RGB", (1024, 1024), "#cda978")
    draw = ImageDraw.Draw(image)
    draw.ellipse((110, 181, 924, 889), fill="#967651")
    draw.ellipse((96, 158, 910, 866), fill="#e6e4d9", outline="#726f66", width=11)
    draw.ellipse((151, 200, 855, 816), fill="#faf7ec", outline="#a8a49a", width=8)
    draw.ellipse((334, 612, 710, 713), fill="#b6a5a0")
    draw.line([(505, 390), (528, 320), (563, 286)], fill="#614028", width=20)
    draw.ellipse((535, 305, 666, 356), fill="#467039")
    draw.ellipse((323, 342, 572, 680), fill="#bc292b")
    draw.ellipse((459, 346, 708, 680), fill="#bc292b")
    draw.ellipse((366, 393, 425, 490), fill="#df6560")
    image.resize((width, height), Image.Resampling.LANCZOS).save(path)


def _posterior_noise(seed, shape):
    # MT19937 and Box–Muller match the native seed contract without using
    # any native denoising, preprocessing or model math in the reference.
    count = math.prod(shape)
    raw = np.random.RandomState(seed).randint(0, 2**32, size=(count + 1) // 2 * 2, dtype=np.uint32)
    uniform = (raw.astype(np.float64) + 0.5) * 2.0**-32
    radius = np.sqrt(-2.0 * np.log(uniform[::2]))
    angle = 2.0 * math.pi * uniform[1::2]
    noise = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1).reshape(-1)
    return noise[:count].astype(np.float32).reshape(shape)


def _reference(model, image, case, output, noise, manifest):
    from unittest.mock import patch

    import torch
    from diffusers import AutoencoderKL, OmniGenPipeline
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    from PIL import Image

    vae = AutoencoderKL.from_pretrained(model / "vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = OmniGenPipeline.from_pretrained(model, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    # Diffusers may initialize the persistent patch position buffer in FP32
    # when accelerate is absent. Keep the full transformer in its training dtype.
    pipe.transformer.to(dtype=torch.bfloat16)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    seeds = iter([case["seed"] ^ 0x45CC581D, case["seed"] ^ 0xEF959ED9])

    def sample(distribution, generator=None):
        gaussian = _posterior_noise(next(seeds), tuple(distribution.mean.shape))
        noise_tensor = torch.from_numpy(gaussian).to(distribution.mean)
        return distribution.mean + distribution.std * noise_tensor

    with Image.open(image) as opened, torch.inference_mode(), patch.object(
        DiagonalGaussianDistribution, "sample", sample
    ):
        result = pipe(
            prompt=case["prompt"], input_images=[opened.convert("RGB")],
            height=manifest["image_height"], width=manifest["image_width"],
            latents=torch.from_numpy(noise).to("cuda"), num_inference_steps=case["num_inference_steps"],
            guidance_scale=case["guidance_scale"], img_guidance_scale=case["image_guidance_scale"],
        ).images[0]
        assert next(seeds, None) is None, "Diffusers did not sample both conditioning posteriors"
        result.save(output)


def _check_request_preflight(binary, runtime, bundle, source, tmp_path):
    bad_image = tmp_path / "wrong-profile.png"
    _make_input(bad_image, 256, 256)
    bad_latents = tmp_path / "wrong-size.f32"
    np.zeros(1, dtype="<f4").tofile(bad_latents)
    # Wrong input geometry and replay length take precedence over conditioning.
    incompatible_prompt = "<img><|image_2|></img>"
    common = [
        str(binary), "generate-image", str(bundle), "--runtime-root", str(runtime),
        "--prompt", incompatible_prompt, "--output", str(tmp_path / "rejected.png"),
    ]
    for args, error in (
        (["--image", str(bad_image)], "RGB image exactly matching the build profile"),
        (["--image", str(source), "--initial-latents-raw", str(bad_latents)],
         "initial latents need contiguous"),
    ):
        result = subprocess.run(common + args, text=True, capture_output=True, timeout=1800, check=False)
        assert result.returncode != 0
        assert error in result.stderr, result.stderr


@pytest.mark.parametrize("case_name", sorted(CASES))
@covers_variant(precision="bf16")
@pytest.mark.gpu
def test_e2e(case_name, request, tmp_path):
    _require_selection(case_name, request)
    import torch

    case = CASES[case_name]
    manifest = CASE_MANIFESTS[case_name]
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    model = _model_dir(manifest)
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    native_tokenizer_test = build_dir / "families" / FAMILY / "test_omnigen_conditioning"
    subprocess.run([str(native_tokenizer_test), str(model / "tokenizer/tokenizer.json")],
                   check=True, timeout=60)
    h, w = manifest["image_height"], manifest["image_width"]
    source = tmp_path / "model-input.png"
    _make_input(source, h, w)
    assert _pixels(source).shape == (h, w, 3)

    bundle = tmp_path / manifest["bundle"]
    build(BuildRequest(model_dir=model, output_path=bundle, family=FAMILY, task=manifest["task"],
                       precision=manifest["precision"], tensor_parallel_size=manifest["tensor_parallel_size"],
                       image_height=h, image_width=w, quantization=manifest.get("quantization")))
    _check_request_preflight(binary, runtime, bundle, source, tmp_path)
    generator = torch.Generator("cpu").manual_seed(case["seed"])
    noise = torch.randn((1, 4, h // 8, w // 8), generator=generator, dtype=torch.float32).numpy()
    replay = tmp_path / "initial-latents.f32"
    noise.astype("<f4").tofile(replay)
    record_evidence("inputs", {
        "image": source, "prompt": case["prompt"],
        "initial_latents": replay, "initial_latents_shape": list(noise.shape),
        "initial_latents_dtype": "little-endian float32", "seed": case["seed"],
        "guidance_scale": case["guidance_scale"], "image_guidance_scale": case["image_guidance_scale"],
        "steps": case["num_inference_steps"],
    })
    native = tmp_path / "native.png"
    subprocess.run([
        str(binary), "generate-image", str(bundle), "--runtime-root", str(runtime), "--image", str(source),
        "--prompt", case["prompt"], "--output", str(native), "--initial-latents-raw", str(replay),
        "--set", f"num_steps={case['num_inference_steps']}",
        "--set", f"seed={case['seed']}",
        "--set", f"guidance_scale={case['guidance_scale']}",
        "--set", f"image_guidance_scale={case['image_guidance_scale']}",
    ], check=True, timeout=1800)
    record_evidence("native", {"image": native})
    reference = tmp_path / "reference.png"
    _reference(model, source, case, reference, noise, manifest)
    native_rgb, reference_rgb = _pixels(native), _pixels(reference)
    assert native_rgb.shape == reference_rgb.shape == (h, w, 3)
    native_psnr = _psnr(native_rgb, reference_rgb)
    no_edit_psnr = _psnr(_pixels(source), reference_rgb)
    path = TEST_ROOT / "thresholds" / f"{case_name}.json"
    thresholds = json.loads(path.read_text(encoding="utf-8"))["threshold_overrides"]
    calibration = CALIBRATION[case_name]
    checks = [
        ("psnr_db", "Native vs Diffusers PSNR (dB)", native_psnr, thresholds["min_psnr_db"]),
        ("no_edit_margin_db", "PSNR gain over returning the unchanged input (dB)",
         native_psnr - no_edit_psnr, thresholds["min_no_edit_margin_db"]),
    ]
    record_evidence("reference", {"image": reference, "implementation": "Diffusers OmniGenPipeline"})
    record_evidence("reference_comparison", {
        "label": "OmniGen edit with identical source pixels and noise",
        "calibration": calibration,
        "scope": "independent_reference", "enforced": True, "native": native, "reference": reference,
        "checks": [
            {"name": name, "label": label, "scope": "independent_reference",
             "actual": actual, "operator": ">=", "expected": threshold, "passed": actual >= threshold}
            for name, label, actual, threshold in checks
        ],
    })
    for _, label, actual, threshold in checks:
        assert actual >= threshold, f"{label}: {actual:.3f} < {threshold:.3f}"
