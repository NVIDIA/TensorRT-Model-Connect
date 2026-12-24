# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Full Lumina-Image 2.0 comparison using one prompt and one initial noise tensor."""

import json
import math
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tools.e2e_evidence import record_evidence

FAMILY = "lumina2"
ROOT = Path(__file__).parent
CASES = tuple(sorted(path.stem for path in (ROOT / "manifests").glob("*.json")))


ELSEWHERE = "lumina2-other-family"


def _names(values):
    return {value.strip() for argument in values for value in argument.split(",") if value.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _names(config.getoption("--e2e-model") or [])
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            value.strip() for value in Path(models_file).read_text(encoding="utf-8").splitlines()
            if value.strip() and not value.lstrip().startswith("#")
        )
    cases = _names(config.getoption("--e2e-testcase") or [])
    if not models and not cases:
        skip = pytest.mark.skip(reason="select a Lumina 2 E2E case")
        params = [pytest.param(case, marks=skip) for case in CASES]
    elif models and not models.intersection({FAMILY, *CASES}):
        params = []
    else:
        params = [
            case for case in CASES
            if (not cases or case in cases) and (not models or FAMILY in models or case in models)
        ]
        if not params and models:
            raise pytest.UsageError("Lumina 2 selectors matched no case")
        params = params or [ELSEWHERE]
    metafunc.parametrize("case_name", params)


def _require_known_case(case_name, request):
    requested = _names(request.config.getoption("--e2e-testcase") or [])
    if requested:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and re.fullmatch(r"test_.*e2e", item.originalname or "")
        } - {ELSEWHERE}
        missing = requested - collected
        if missing:
            pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name == ELSEWHERE:
        pytest.skip("The selection belongs to another collected family")


def _reference(model, case, latents_path, shape):
    import torch
    from diffusers import Lumina2Pipeline

    # Re-read the exact raw file the native CLI consumed.
    noise = np.fromfile(latents_path, dtype="<f4").reshape(shape)
    original_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    original_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    pipeline = None
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pipeline = Lumina2Pipeline.from_pretrained(
            model, torch_dtype=torch.float32, local_files_only=True, use_safetensors=True,
        ).to("cuda")
        pipeline.set_progress_bar_config(disable=True)
        settings = {
            "prompt": case["prompt"],
            "negative_prompt": case["negative_prompt"],
            "height": shape[2] * 8,
            "width": shape[3] * 8,
            "num_inference_steps": case["num_inference_steps"],
            "guidance_scale": case["guidance_scale"],
            "cfg_trunc_ratio": case["cfg_trunc_ratio"],
            "output_type": "np",
        }
        outputs = []
        with torch.inference_mode():
            for overrides in ({}, {"cfg_normalization": False}):
                # Both runs start from the exact bytes given to the native CLI.
                output = pipeline(
                    **settings, **overrides, latents=torch.from_numpy(noise).to("cuda"),
                ).images[0]
                assert np.isfinite(output).all()
                outputs.append((np.clip(output, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        return outputs
    finally:
        del pipeline
        torch.backends.cuda.matmul.allow_tf32 = original_matmul_tf32
        torch.backends.cudnn.allow_tf32 = original_cudnn_tf32
        torch.cuda.empty_cache()


def _psnr(actual, expected):
    mse = float(np.mean(np.square(actual.astype(np.float64) - expected)))
    return 99.0 if mse == 0.0 else 10.0 * math.log10(255.0**2 / mse)


@pytest.mark.gpu
def test_checkpoint_e2e(case_name, tmp_path, request):
    _require_known_case(case_name, request)

    from huggingface_hub import snapshot_download
    from PIL import Image

    from families.lumina2.tests.tokenizer_parity import check_tokenizer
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
    check_tokenizer(native_build / "test_lumina2_tokenizer", model / "tokenizer/tokenizer.json", case["prompt"])
    bundle = tmp_path / manifest["bundle"]
    build(BuildRequest(
        model_dir=model, output_path=bundle, family=FAMILY, task=manifest["task"],
        precision=manifest["precision"], image_height=height, image_width=width,
        tensor_parallel_size=manifest["tensor_parallel_size"],
        quantization=manifest.get("quantization"),
    ))

    shape = (1, 16, height // 8, width // 8)
    latents_path = tmp_path / "latents.f32"
    np.random.default_rng(case["seed"]).standard_normal(shape, dtype=np.float32).astype("<f4").tofile(latents_path)
    record_evidence("inputs", {
        **case, "latents_file": str(latents_path), "initial_latents": np.fromfile(latents_path, dtype="<f4").reshape(shape),
        "height": height, "width": width,
    })
    native_path, reference_path = tmp_path / "native.png", tmp_path / "reference.png"
    command = [
        str(binary), "generate-image", str(bundle), "--runtime-root", str(runtime),
        "--prompt", case["prompt"], "--output", str(native_path), "--initial-latents-raw", str(latents_path),
        "--set", f"negative_prompt={case['negative_prompt']}",
        "--set", f"num_steps={case['num_inference_steps']}",
        "--set", f"guidance_scale={case['guidance_scale']}",
        "--set", f"cfg_trunc_ratio={case['cfg_trunc_ratio']}",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=1800)
    assert result.returncode == 0, result.stderr
    with Image.open(native_path) as native_file:
        native = np.asarray(native_file.convert("RGB"))
    record_evidence("native", {"image": native_path})
    reference, defective = _reference(model, case, latents_path, shape)
    Image.fromarray(reference).save(reference_path)
    record_evidence("reference", {"image": reference_path})
    assert native.shape == reference.shape == defective.shape == (height, width, 3)

    # Each case sets its own bound. One full 1024² RGB case on Blackwell
    # measured 46.81 dB for the FP32 native path and 18.47 dB with CFG
    # normalization disabled.
    minimum = float(case["min_psnr_db"])
    psnr = _psnr(native, reference)
    record_evidence("reference_comparison", {
        "label": "Lumina-Image 2.0 text-to-image",
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [{
            "name": "psnr", "label": "RGB PSNR (dB)", "scope": "independent_reference",
            "actual": psnr, "operator": ">=", "expected": minimum, "passed": psnr >= minimum,
        }],
    })
    assert psnr >= minimum, f"native vs Diffusers PSNR {psnr:.3f} dB is below {minimum:.1f} dB"

    defective_psnr = _psnr(defective, reference)
    record_evidence("negative_control", {
        "name": "CFG normalization disabled",
        "rgb_samples": native.size,
        "healthy_psnr_db": psnr,
        "psnr_db": defective_psnr,
        "min_psnr_db": minimum,
    })
    assert defective_psnr < minimum, "omitting CFG normalization must fail the reference criterion"

    for language in ("c", "cpp"):
        consumer = native_build / f"test_lumina2_sdk_{language}"
        command = [str(consumer), str(bundle), str(runtime), case["prompt"], str(height), str(width)]
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=600)
        record_evidence(f"sdk_{language}", {"stdout": completed.stdout, "stderr": completed.stderr[-2000:]})
        assert completed.returncode == 0, (language, completed.stdout, completed.stderr)
