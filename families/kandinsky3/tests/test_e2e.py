# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kandinsky 3 native TextToImage versus the official Diffusers pipeline."""

import json
import math
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

from .reference import gaussian, generate

FAMILY = "kandinsky3"
MANIFEST = json.loads(
    (Path(__file__).parent / "manifests" / "kandinsky-3.json").read_text(encoding="utf-8")
)
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
FAMILY_PATH = Path(__file__).resolve().parents[1]


def _selectors(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in value.split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    model_filters = _selectors(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    case_filters = _selectors(config, "--e2e-testcase")
    if not model_filters and not case_filters:
        metafunc.parametrize(
            "case_name",
            [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(reason="direct E2E requires an explicit E2E selector"),
                )
                for name in CASES
            ],
        )
        return
    selected = [
        name
        for name in CASES
        if (not model_filters or model_filters.intersection((FAMILY, MANIFEST["name"], name)))
        and (not case_filters or name in case_filters)
    ]
    family_aliases = {FAMILY, MANIFEST["name"], *CASES}
    only_family_paths = bool(config.args) and all(
        Path(path.split("::", 1)[0]).resolve().is_relative_to(FAMILY_PATH) for path in config.args
    )
    only_this_family = model_filters <= family_aliases if model_filters else only_family_paths
    if only_this_family and (not selected or case_filters - CASES.keys()):
        raise pytest.UsageError("Kandinsky 3 E2E selection names an unknown or incompatible case")
    if case_filters and not selected and (not model_filters or model_filters & family_aliases):
        selected = [None]
    metafunc.parametrize("case_name", selected)


def _require_another_selected_case(request):
    requested = _selectors(request.config, "--e2e-testcase")
    for item in request.session.items:
        if not (getattr(item, "originalname", "") or "").endswith("e2e"):
            continue
        params = getattr(getattr(item, "callspec", None), "params", {})
        case = params.get("case_name", params.get("case"))
        if isinstance(case, dict):
            case = case.get("name")
        if isinstance(case, str) and case in requested:
            pytest.skip("selected a testcase from another family")
    pytest.fail("Requested testcase does not match any collected E2E case")


def _check_bundle_tokenizer(bundle, directory):
    from transformers import T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(directory / "tokenizer", local_files_only=True)
    prompts = [
        "",
        "A red bicycle by a white brick wall.",
        "café\u00a0Кандинский 中文",
        "sun ☀️🤔 and emoji 😎🐱",
        "red▁bicycle",
        "red <extra_id_0> red",
        "letter[new_id_2]word",
        "a " * 150,
    ]
    expected = tokenizer(prompts, padding="max_length", max_length=128, truncation=True)
    probe = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_kandinsky3_tokenizer"
    encoded = subprocess.run(
        [str(probe), str(bundle)],
        input=json.dumps(prompts),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    results = json.loads(encoded.stdout)
    assert len(results) == len(prompts)
    for index, actual in enumerate(results):
        assert actual["input_ids"] == expected["input_ids"][index]
        assert actual["attention_mask"] == expected["attention_mask"][index]


@pytest.fixture(scope="module")
def built_model(tmp_path_factory):
    from huggingface_hub import snapshot_download

    directory = Path(
        snapshot_download(
            MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
            allow_patterns=[
                "model_index.json",
                "tokenizer/*",
                "scheduler/*",
                "movq/*",
                "unet/*",
                "text_encoder/*",
            ],
        )
    )
    size = MANIFEST["image_height"]
    bundle = tmp_path_factory.mktemp("kandinsky3") / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=directory,
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            max_sequence_length=MANIFEST["max_sequence_length"],
            image_height=size,
            image_width=MANIFEST["image_width"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    _check_bundle_tokenizer(bundle, directory)
    return directory, bundle, size


def test_reference_e2e(case_name, request, tmp_path):
    import numpy as np
    from PIL import Image
    import torch

    if case_name is None:
        _require_another_selected_case(request)
    directory, bundle, size = request.getfixturevalue("built_model")
    case = CASES[case_name]
    native = tmp_path / "native.png"
    reference = tmp_path / "reference.png"
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    prompt = prompt_file.read_text(encoding="utf-8")
    initial_latents = tmp_path / "initial-latents.raw"
    np.fromiter(
        gaussian(case["seed"] ^ 0x9E3779B9), dtype=np.float32, count=4 * (size // 8) ** 2
    ).tofile(initial_latents)
    command = [
        os.environ["TRTMC_BINARY"],
        "generate-image",
        str(bundle),
        "--runtime-root",
        os.environ["TRTMC_RUNTIME_ROOT"],
        "--prompt",
        prompt,
        "--initial-latents-raw",
        str(initial_latents),
        "--output",
        str(native),
        "--seed",
        str(case["seed"]),
        "--num-steps",
        str(case["num_steps"]),
        "--guidance-scale",
        str(case["guidance_scale"]),
    ]
    if "negative_prompt" in case:
        command.extend(["--negative-prompt", case["negative_prompt"]])
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_file": prompt_file,
            "initial_latents": initial_latents,
            "negative_prompt": case.get("negative_prompt"),
            "seed": case["seed"],
            "num_steps": case["num_steps"],
            "guidance_scale": case["guidance_scale"],
            "height": size,
            "width": size,
        },
    )
    record_evidence("checkpoint", {"hf_id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})
    subprocess.run(command, check=True, capture_output=True, text=True, timeout=1800)
    try:
        expected = generate(directory, prompt, size, case, initial_latents)
    finally:
        torch.cuda.empty_cache()
    Image.fromarray(expected).save(reference)
    with Image.open(native) as image:
        assert image.mode == "RGB"
        actual = np.asarray(image)
    assert actual.shape == expected.shape == (size, size, 3)
    mse = float(np.mean((actual.astype(np.float64) - expected.astype(np.float64)) ** 2))
    psnr = 10.0 * math.log10(255.0**2 / max(mse, 1.0e-12))
    # Calibration for these two seeded 512x512 cases: native vs. Diffusers gave
    # 69.77 and 75.60 dB on an NVIDIA Blackwell GPU with TensorRT 11.1. Disabling
    # guidance gave 12.43 and 14.46 dB against the same-input guided references.
    minimum = case["min_psnr_db"]
    record_evidence("native", {"image": native})
    record_evidence("reference", {"image": reference})
    record_evidence(
        "reference_comparison",
        {
            "label": "Text-to-image parity with Diffusers",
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
                    "expected": minimum,
                    "passed": psnr >= minimum,
                }
            ],
        },
    )
    assert psnr >= minimum
