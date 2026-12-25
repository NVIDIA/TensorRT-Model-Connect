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

from families.lumina.tests.reference import LATENT_SHAPE, generate
from tools.variant_coverage import covers_variant
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "lumina"
CASE = "lumina-next-sft-1024"
FP8_CASE = "lumina-next-sft-1024-fp8"
# The FP8 case quantizes the denoiser at build time (``quantization`` in its manifest).
CASES = (CASE, FP8_CASE)
TEST_ROOT = Path(__file__).parent
ELSEWHERE = "lumina-other-family"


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
            pytest.param(CASE, marks=pytest.mark.skip(reason="select the Lumina-Next E2E case"))
        ]
    elif models and not models.intersection({FAMILY, *CASES}):
        params = []
    elif not cases:
        params = list(CASES)
    elif cases.intersection(CASES):
        params = [name for name in CASES if name in cases]
    elif models:
        raise pytest.UsageError("Lumina-Next selectors matched no case")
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


def _check_tokenizer(binary, tokenizer_dir, tmp_path, prompt):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    from families.lumina.tokenizer_asset import tokenizer_asset

    native_asset = tmp_path / "tokenizer.bpe"
    native_asset.write_bytes(tokenizer_asset(tokenizer_dir))
    reference = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    pipeline_tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    captions = (
        "",
        prompt,
        "café, naïve! 東京",
        "multiple  spaces and\ttabs",
        "🖼️!",
        "café <eos>  <bos>",
        "<unused0><mask>hello<pad>",
        "word " * 300,
        "\x1c ΟΣ Café\u3000",
    )
    captured_native = []
    captured_reference = []
    for mode, limit in (("negative", 8), ("negative", 16), ("negative", 24), ("positive", 256)):
        reference.enable_truncation(limit)
        completed = subprocess.run(
            [str(binary), str(native_asset), str(limit), mode],
            input="\n".join(captions) + "\n",
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert completed.returncode == 0, completed.stderr[-4000:]
        actual_ids = [list(map(int, line.split())) for line in completed.stdout.splitlines()]
        reference_captions = (
            [caption.lower().strip() for caption in captions] if mode == "positive" else captions
        )
        reference_ids = pipeline_tokenizer(
            list(reference_captions), truncation=True, max_length=limit
        ).input_ids
        assert reference_ids == [reference.encode(caption).ids for caption in reference_captions]
        fields = dict(mode=mode, limit=limit, captions=captions)
        captured_native.append(dict(**fields, ids=actual_ids))
        captured_reference.append(dict(**fields, ids=reference_ids))
    actual_path = tmp_path / "native-tokenizer.json"
    reference_path = tmp_path / "reference-tokenizer.json"
    actual_path.write_text(json.dumps(captured_native), encoding="utf-8")
    reference_path.write_text(json.dumps(captured_reference), encoding="utf-8")
    matched = sum(a == b for a, b in zip(captured_native, captured_reference, strict=True))
    record_evidence(
        "reference_comparison",
        {
            "label": "Gemma caption tokenizer",
            "scope": "independent_reference",
            "enforced": True,
            "native": actual_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "token_ids",
                    "label": "Caption batches with identical token IDs",
                    "scope": "independent_reference",
                    "actual": matched,
                    "operator": "==",
                    "expected": len(captured_reference),
                    "passed": matched == len(captured_reference),
                },
            ],
        },
    )
    assert captured_native == captured_reference


@covers_variant(precision="bf16")
@covers_variant(precision="bf16", quantization="fp8")
def test_e2e(case_name, tmp_path, request):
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
    _check_tokenizer(
        native_dir / "test_lumina_tokenizer", model_dir / "tokenizer", tmp_path, case["prompt"]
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
    np.random.default_rng(case["seed"]).standard_normal(LATENT_SHAPE, dtype=np.float32).astype(
        "<f4"
    ).tofile(initial_path)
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
    if case["negative_prompt"]:
        command.extend(("--negative-prompt", case["negative_prompt"]))
    completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=1800)
    record_evidence(
        "native", {"image": native, "argv": command, "stderr": completed.stderr[-4000:]}
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    reference = tmp_path / "reference.png"
    initial = np.fromfile(initial_path, dtype="<f4").reshape(LATENT_SHAPE)
    generate(model_dir, case, initial, reference)
    record_evidence("reference", {"image": reference, "implementation": "Diffusers LuminaPipeline"})
    with Image.open(native) as native_image, Image.open(reference) as reference_image:
        a = np.asarray(native_image, dtype=np.float64)
        b = np.asarray(reference_image, dtype=np.float64)
    assert a.shape == b.shape == (manifest["image_height"], manifest["image_width"], 3)
    smallest_rgb_std = min(float(a.std()), float(b.std()))
    # The three matched GB300 requests had RGB deviations from 43.27 to
    # 56.63. A solid-color output has zero deviation.
    min_rgb_std = float(np.nextafter(5.0, np.inf))
    mse = float(np.mean((a - b) ** 2))
    psnr = float(10 * np.log10(255**2 / max(mse, 1e-12)))
    # GB300 with TensorRT 11.5: three matched requests scored 35.78–38.33 dB.
    # CFG disabled, wrong caption and swapped rotary axes scored 3.57–12.60 dB.
    # FP8, TensorRT 11.5: 32.57 dB on B200 and 32.51 dB on B300; activation
    # scales x0.1 and x0.3 scored 20.13 and 26.52 dB on B200.
    min_psnr = 29.0 if case_name == FP8_CASE else 22.0
    record_evidence(
        "reference_comparison",
        {
            "label": "Image from matched prompt, initial latents",
            "scope": "independent_reference",
            "enforced": True,
            "native": native,
            "reference": reference,
            "checks": [
                {
                    "name": "rgb_std",
                    "label": "Lower RGB standard deviation of the two images",
                    "scope": "contract",
                    "actual": smallest_rgb_std,
                    "operator": ">=",
                    "expected": min_rgb_std,
                    "passed": smallest_rgb_std >= min_rgb_std,
                },
                {
                    "name": "psnr",
                    "label": "RGB PSNR (dB)",
                    "scope": "independent_reference",
                    "actual": psnr,
                    "operator": ">=",
                    "expected": min_psnr,
                    "passed": psnr >= min_psnr,
                },
            ],
        },
    )
    assert smallest_rgb_std >= min_rgb_std
    assert psnr >= min_psnr, f"{case_name}: {psnr:.2f} dB < {min_psnr:.2f} dB"
