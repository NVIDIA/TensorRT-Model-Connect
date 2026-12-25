# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline real-checkpoint image generation against the Diffusers pipeline."""

import gc
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
_MANIFEST = next(m for m in _MANIFESTS if m["name"] == "hunyuan-image-2.1")
assert all(
    (m["hf_id"], m["hf_revision"]) == (_MANIFEST["hf_id"], _MANIFEST["hf_revision"])
    for m in _MANIFESTS
)
_CASES = {case["name"]: (m, case) for m in _MANIFESTS for case in m["testcases"]}
# Two matched full-size pairs scored 30.03 and 23.93 dB; their swapped references scored at most 7.45 dB.
_PSNR_MINIMUM_DB = 22.0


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
    for manifest, case in _CASES.values():
        name = case["name"]
        if models and not models.intersection({manifest["name"], manifest["family"], name}):
            continue
        if cases and name not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select a HunyuanImage E2E case")]
        params.append(pytest.param(name, id=name, marks=marks))
    known = {_MANIFEST["family"], *(m["name"] for m in _MANIFESTS), *_CASES}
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


def _reference_guidance(pipe):
    fields = {
        "scale": "guidance_scale",
        "projected_scale": "adaptive_projected_guidance_scale",
        "momentum": "adaptive_projected_guidance_momentum",
        "norm_threshold": "adaptive_projected_guidance_rescale",
        "eta": "eta",
        "projected_start_step": "adaptive_projected_guidance_start_step",
    }
    return {
        name: {key: getattr(getattr(pipe, name), field) for key, field in fields.items()}
        for name in ("guider", "ocr_guider")
    }


def _check_guidance(bundle, reference):
    with bundle.open("rb") as stream:
        assert stream.read(8) == b"BUNDLE\x01\x00"
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        section = header["sections"]["runtime.json"]
        stream.seek(16 + size + section["offset"])
        runtime = json.loads(stream.read(section["length"]))
    native = {name: runtime[name] for name in ("guider", "ocr_guider")}
    record_evidence("guidance", {"native": native, "reference": reference})
    agreements = sum(native[name] == reference[name] for name in native)
    assert agreements == len(native)
    return agreements


def reference_image(checkpoint, case, prompt_file, latent_file, helpers, tmp_path, height, width):
    import torch
    from diffusers import HunyuanImagePipeline

    precision = {"bf16": torch.bfloat16}[case["reference_precision"]]
    pipe = HunyuanImagePipeline.from_pretrained(
        checkpoint,
        dtype={"default": precision, "text_encoder_2": torch.float32},
        local_files_only=True,
    )
    guidance = _reference_guidance(pipe)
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
    return actual, guidance


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    return {
        m["name"]: tmp_path_factory.mktemp("hunyuan_image_bundle") / m["bundle"] for m in _MANIFESTS
    }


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


def test_e2e(case_name, checkpoint, native_helpers, bundles, tmp_path, monkeypatch):
    from PIL import Image
    import torch

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)

    manifest, case = _CASES[case_name]
    bundle = bundles[manifest["name"]]
    height, width = manifest["image_height"], manifest["image_width"]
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
        reference, guidance = reference_image(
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
                    manifest["family"],
                    manifest["task"],
                    manifest["precision"],
                    image_height=height,
                    image_width=width,
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    quantization=manifest.get("quantization"),
                )
            )
        guidance_agreements = _check_guidance(bundle, guidance)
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

    def psnr(actual, expected):
        actual = np.asarray(actual, dtype=np.float32)
        expected = np.asarray(expected, dtype=np.float32)
        mse = float(np.mean(((actual - expected) / 255) ** 2, dtype=np.float64))
        return float(-10 * np.log10(max(mse, 1e-12)))

    full_minimum = case.get("psnr_db", _PSNR_MINIMUM_DB)
    thumbnail_minimum = case.get("thumbnail_psnr_db", _PSNR_MINIMUM_DB)
    with Image.open(actual_png) as actual, Image.open(reference_png) as expected:
        assert actual.size == expected.size == (width, height)
        full_psnr = psnr(actual, expected)
        thumbnail = (256, 256)
        thumbnail_psnr = psnr(
            actual.resize(thumbnail, Image.Resampling.BOX),
            expected.resize(thumbnail, Image.Resampling.BOX),
        )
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
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": value,
                    "operator": ">=",
                    "expected": minimum,
                    "passed": value >= minimum,
                }
                for name, label, value, minimum in (
                    ("psnr", "Full-resolution image PSNR (dB)", full_psnr, full_minimum),
                    (
                        "thumbnail_psnr",
                        "256×256 image PSNR (dB)",
                        thumbnail_psnr,
                        thumbnail_minimum,
                    ),
                )
            ]
            + [
                {
                    "name": "guidance_agreements",
                    "label": "Matching native and reference guidance policies",
                    "scope": "independent_reference",
                    "actual": guidance_agreements,
                    "operator": "==",
                    "expected": len(guidance),
                    "passed": guidance_agreements == len(guidance),
                }
            ],
        },
    )
    print(f"{case_name}: PSNR {full_psnr:.2f} dB, 256x256 PSNR {thumbnail_psnr:.2f} dB")
    assert full_psnr >= full_minimum
    assert thumbnail_psnr >= thumbnail_minimum
