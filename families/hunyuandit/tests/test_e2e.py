# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned checkpoint through the native text-to-image Task and Diffusers."""

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from families.hunyuandit.tests.reference import LATENT_SHAPE, generate, noise
from families.hunyuandit.tests.tokenizer_parity import check_tokenizers
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "hunyuandit"
CASE = "hunyuandit-distilled-1024"
# The FP8 case quantizes the denoiser at build time (``quantization`` in its manifest).
CASES = (CASE, "hunyuandit-distilled-1024-fp8")
TEST_ROOT = Path(__file__).parent
ELSEWHERE = "hunyuandit-other-family"


def _names(values):
    return {item.strip() for raw in values for item in raw.split(",") if item.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _names(config.getoption("--e2e-model") or [])
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        lines = Path(model_file).read_text(encoding="utf-8").splitlines()
        models.update(
            line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _names(config.getoption("--e2e-testcase") or [])
    if not models and not cases:
        params = [
            pytest.param(CASE, marks=pytest.mark.skip(reason="select the HunyuanDiT E2E case"))
        ]
    elif models and not models.intersection({FAMILY, *CASES}):
        params = []
    elif not cases:
        params = list(CASES)
    elif cases.intersection(CASES):
        params = [name for name in CASES if name in cases]
    elif models:
        raise pytest.UsageError("HunyuanDiT selectors matched no case")
    else:
        params = [ELSEWHERE]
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


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def test_e2e(case_name, tmp_path, monkeypatch, request):
    _require_known_case(case_name, request)

    from huggingface_hub import snapshot_download

    manifest = json.loads(
        (TEST_ROOT / "manifests" / f"{case_name}.json").read_text(encoding="utf-8")
    )
    case = manifest["testcases"][0]
    model_dir = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    check_tokenizers(
        native_dir / "test_hunyuandit_tokenize",
        model_dir,
        tmp_path,
        [
            "",
            case["prompt"],
            case["negative_prompt"],
            "一个宇航员在骑马。",
            "Café, naïve!",
            "ＡＩ ǅ",
            "nǐ hǎo がぎ 한국",
            "A\u0378B",
            "word " * 300,
            "[CLS]" * 2000,
        ],
    )
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            image_height=manifest["image_height"],
            image_width=manifest["image_width"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )

    initial_path = tmp_path / "initial_latents.f32"
    noise(np.random.RandomState(case["seed"])).astype("<f4").tofile(initial_path)
    record_evidence(
        "inputs",
        {
            "prompt": case["prompt"],
            "negative_prompt": case["negative_prompt"],
            "seed": case["seed"],
            "num_steps": case["num_inference_steps"],
            "guidance_scale": case["guidance_scale"],
            "initial_latents": initial_path,
        },
    )
    native = tmp_path / "native.png"
    command = [
        str(binary),
        "generate-image",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--prompt",
        case["prompt"],
        "--negative-prompt",
        case["negative_prompt"],
        "--num-steps",
        str(case["num_inference_steps"]),
        "--guidance-scale",
        str(case["guidance_scale"]),
        "--seed",
        str(case["seed"]),
        "--initial-latents-raw",
        str(initial_path),
        "--output",
        str(native),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=1800)
    record_evidence(
        "native", {"image": native, "argv": command, "stderr": completed.stderr[-4000:]}
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    reference = tmp_path / "reference.png"
    initial = np.fromfile(initial_path, dtype="<f4").reshape(LATENT_SHAPE)
    generate(model_dir, case, initial, reference, monkeypatch)
    record_evidence(
        "reference", {"image": reference, "implementation": "Diffusers HunyuanDiTPipeline"}
    )
    with Image.open(native) as native_image, Image.open(reference) as reference_image:
        a = np.asarray(native_image, dtype=np.float64)
        b = np.asarray(reference_image, dtype=np.float64)
    assert a.shape == b.shape == (manifest["image_height"], manifest["image_width"], 3)
    assert a.std() > 5.0 and b.std() > 5.0
    mse = float(np.mean((a - b) ** 2))
    psnr = float(10 * np.log10(255**2 / max(mse, 1e-12)))
    limits = json.loads(
        (TEST_ROOT / "thresholds" / f"{case_name}.json").read_text(encoding="utf-8")
    )
    min_psnr = limits["threshold_overrides"]["min_psnr_db"]
    record_evidence(
        "reference_comparison",
        {
            "label": "Image from matched prompt, initial latents and DDPM noise",
            "scope": "independent_reference",
            "enforced": True,
            "native": native,
            "reference": reference,
            "checks": [
                {
                    "name": "psnr",
                    "label": "RGB PSNR (dB)",
                    "scope": "independent_reference",
                    "actual": psnr,
                    "operator": ">=",
                    "expected": min_psnr,
                    "passed": psnr >= min_psnr,
                }
            ],
        },
    )
    # B200, TensorRT 11.4, two seeds: matched 22.09 and 23.95 dB, missing CFG
    # 17.00 and 14.64 dB. Wrong rotary axis on B300: 13.10 dB on this request.
    assert psnr >= min_psnr, f"{case_name}: {psnr:.2f} dB < {min_psnr:.2f} dB"
