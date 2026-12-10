# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline real-checkpoint image generation against the Diffusers pipeline."""

import gc
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_MANIFEST = json.loads((Path(__file__).parent / "manifests/hunyuan-image-2.1.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models = set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    listing = metafunc.config.getoption("--e2e-models-file")
    if listing:
        models.update(Path(listing).read_text().splitlines())
    cases = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)

    params = []
    for case in _MANIFEST["testcases"]:
        name = case["name"]
        if models and not models.intersection({_MANIFEST["name"], _MANIFEST["family"], name}):
            continue
        if cases and name not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select a HunyuanImage E2E case")]
        params.append(pytest.param(name, id=name, marks=marks))
    known = {_MANIFEST["name"], _MANIFEST["family"], *(c["name"] for c in _MANIFEST["testcases"])}
    if models.intersection(known) and not params:
        raise pytest.UsageError("HunyuanImage model and testcase selectors match no case")
    metafunc.parametrize("case_name", params)


@pytest.fixture(scope="module")
def checkpoint():
    override = os.environ.get("TRTMC_HUNYUAN_IMAGE_MODEL_DIR")
    if override:
        return Path(override)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def native_helpers():
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    targets = [
        "test_hunyuan_image_sdk_cpp",
        "test_hunyuan_image_sdk_c",
        "test_hunyuan_image_tokenizer",
    ]
    subprocess.run(
        ["cmake", "--build", native_build, "--target", *targets], check=True, timeout=1800
    )
    return native_build


def check_tokenizers(checkpoint, binary, tmp_path, reference, case_prompt):
    from diffusers.pipelines.hunyuan_image.pipeline_hunyuanimage import extract_glyph_text

    from families.hunyuan_image.model import _tokenizer

    prompts = [
        case_prompt,
        "",
        "A Café and a Cafe\u0301",
        "## Hunyuan ### tags #### punctuation",
        'He said "Hello" and ‘你好’.\n\tNumbers 2026 and 123.',
        "She's here. They'RE not! <|im_end|>\n",
        "A sign that reads '<extra_id_9>'.",
        " ".join(["test"] * 1050),
        "A note saying '" + ("你好" * 80) + "'.",
    ]
    asset = tmp_path / "tokenizer.json"
    asset.write_bytes(_tokenizer(checkpoint, 152064, 1510))
    response = subprocess.run(
        [binary, asset],
        input=json.dumps(prompts),
        text=True,
        capture_output=True,
        check=True,
        timeout=90,
    )
    results = json.loads(response.stdout)
    for request, actual in zip(prompts, results, strict=True):
        expected = reference.tokenizer(
            reference.prompt_template_encode.format(request),
            max_length=1034,
            padding="max_length",
            truncation=True,
        )
        assert actual["text_ids"] == expected["input_ids"]
        assert actual["text_mask"] == expected["attention_mask"][34:]
        glyph = extract_glyph_text(request)
        if glyph is None:
            assert not actual["glyph_ids"]
            assert actual["glyph_mask"] == [0] * 128
            continue
        expected = reference.tokenizer_2(
            glyph, max_length=128, padding="max_length", truncation=True
        )
        assert actual["glyph_ids"] == expected["input_ids"]
        assert actual["glyph_mask"] == expected["attention_mask"]


def reference_image(checkpoint, case, prompt_file, latent_file, helpers, tmp_path, height, width):
    import torch
    from diffusers import HunyuanImagePipeline

    precision = {"bf16": torch.bfloat16}[case["reference_precision"]]
    pipe = HunyuanImagePipeline.from_pretrained(
        checkpoint,
        dtype={"default": precision, "text_encoder_2": torch.float32},
        local_files_only=True,
    )
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    prompt = prompt_file.read_text(encoding="utf-8")
    check_tokenizers(checkpoint, helpers / "test_hunyuan_image_tokenizer", tmp_path, pipe, prompt)
    noise = np.fromfile(latent_file, dtype=np.float32).reshape(1, 64, height // 32, width // 32)
    latents = torch.from_numpy(noise).to(device="cuda", dtype=precision)
    # Each E2E case owns the reference's APG momentum.
    with torch.inference_mode():
        actual = pipe(
            prompt,
            negative_prompt="",
            height=height,
            width=width,
            latents=latents,
            num_inference_steps=case["num_inference_steps"],
            output_type="np",
        ).images[0]
    del pipe, latents
    gc.collect()
    torch.cuda.empty_cache()
    return actual


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return tmp_path_factory.mktemp("hunyuan_image_bundle") / _MANIFEST["bundle"]


def _native_image(case, prompt_file, latent_file, bundle_path, helpers, tmp_path, height, width):
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    output = tmp_path / "native.f32"
    argv = [
        helpers / f"test_hunyuan_image_sdk_{case['consumer']}",
        bundle_path,
        runtime,
        prompt_file,
        latent_file,
        str(case["num_inference_steps"]),
        output,
    ]
    record_evidence("commands", {"argv": [str(arg) for arg in argv]})
    completed = subprocess.run(argv, text=True, capture_output=True, check=True, timeout=1800)
    shape = json.loads(completed.stdout.strip().splitlines()[-1])
    assert shape == {"task": "text_to_image", "height": height, "width": width, "channels": 3}
    return np.fromfile(output, dtype=np.float32).reshape(height, width, 3)


def _png(image, path):
    from PIL import Image

    assert np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1
    Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(path)
    return path


def test_e2e(case_name, checkpoint, native_helpers, bundle, tmp_path, monkeypatch):
    from PIL import Image
    import torch

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

    case = next(case for case in _MANIFEST["testcases"] if case["name"] == case_name)
    height, width = _MANIFEST["image_height"], _MANIFEST["image_width"]
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    latent_file = tmp_path / "initial.f32"
    rng = np.random.default_rng(case["seed"])
    rng.standard_normal((1, 64, height // 32, width // 32), dtype=np.float32).tofile(latent_file)
    record_evidence(
        "inputs",
        {
            "prompt": prompt_file.read_text(encoding="utf-8"),
            "prompt_file": prompt_file,
            "initial_latents": latent_file,
            "seed": case["seed"],
            "num_steps": case["num_inference_steps"],
        },
    )

    with evidence_stage("reference"):
        reference = reference_image(
            checkpoint,
            case,
            prompt_file,
            latent_file,
            native_helpers,
            tmp_path,
            height,
            width,
        )
    with evidence_stage("build"):
        if not bundle.is_file():
            build(
                BuildRequest(
                    checkpoint,
                    bundle,
                    _MANIFEST["family"],
                    _MANIFEST["task"],
                    _MANIFEST["precision"],
                    image_height=height,
                    image_width=width,
                    max_sequence_length=_MANIFEST["max_sequence_length"],
                    tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
                )
            )
    with evidence_stage("native"):
        native = _native_image(
            case,
            prompt_file,
            latent_file,
            bundle,
            native_helpers,
            tmp_path,
            height,
            width,
        )

    actual_png = _png(native, tmp_path / "native.png")
    reference_png = _png(reference, tmp_path / "reference.png")
    thumbnail_size = (256, 256)
    actual_view = np.asarray(
        Image.open(actual_png).resize(thumbnail_size, Image.Resampling.BOX), dtype=np.float64
    )
    reference_view = np.asarray(
        Image.open(reference_png).resize(thumbnail_size, Image.Resampling.BOX), dtype=np.float64
    )
    mse = np.mean(((actual_view - reference_view) / 255) ** 2)
    psnr = float(-10 * np.log10(max(float(mse), 1e-12)))
    # Both same-input cases exceed 24 dB. Swapping their references drops PSNR below 8 dB.
    minimum = 22.0
    record_evidence("native", {"image": actual_png})
    record_evidence("reference", {"image": reference_png})
    record_evidence(
        "reference_comparison",
        {
            "label": case["name"],
            "scope": "independent_reference",
            "enforced": True,
            "native": actual_png,
            "reference": reference_png,
            "checks": [
                {
                    "name": "psnr",
                    "label": "256×256 image PSNR (dB)",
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
