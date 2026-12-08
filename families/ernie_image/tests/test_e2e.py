# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned ERNIE Image checkpoint through the native abstract image generation Task."""

import gc
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/tiny-ernie-image.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"ernie_image", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select ERNIE Image E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_ERNIE_IMAGE_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def check_native_inputs(root, native_build, tmp_path, tokenizer):
    import torch
    from families.ernie_image.model import runtime_tokenizer

    prompts = [
        "Hello world",
        "This is a test",
        "",
        "  Hello  world  ",
        "Hello\nworld\t!",
        "a cat",
        "Café 中文 한국어",
        "I don't know .",
        "<|endoftext|>",
        "x<|endoftext|>Hello",
        "test" * 50,
        "0123456789",
        "hello's we're",
    ]
    seeds = [42, 43, 1234, 0]
    inputs = tmp_path / "inputs.json"
    tokenizer_file = tmp_path / "effective-tokenizer.json"
    tokenizer_file.write_text(json.dumps(runtime_tokenizer(root)))
    inputs.write_text(json.dumps({"prompts": prompts, "seeds": seeds}, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "ernie_image_inputs"), str(tokenizer_file), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for text, ids in zip(prompts, actual["ids"], strict=True):
        assert ids == (tokenizer.encode(text, add_special_tokens=True) or [tokenizer.bos_token_id])
    for seed, values in zip(seeds, actual["noise"], strict=True):
        expected = torch.randn(256, generator=torch.Generator().manual_seed(seed)).numpy()
        np.testing.assert_allclose(values, expected, atol=2e-6, rtol=2e-6)


def test_official_checkpoint_e2e(case_name, tmp_path):
    import torch
    from diffusers import ErnieImagePipeline
    from PIL import Image
    from families.ernie_image.tests.math_check import check_stages, check_nonzero_sampling

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32" and not MANIFEST["trust_remote_code"]
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    if not (native_build / "CMakeCache.txt").is_file():
        raise RuntimeError("ERNIE Image E2E requires TRTMC_NATIVE_BUILD_DIR for an installed runtime")
    helper_build = ["cmake", "--build", str(native_build), "--target", "ernie_image_e2e", "ernie_image_inputs"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    assert (runtime / "libtrtmc_model_ernie_image.so").is_file()
    check_stages(root)
    check_nonzero_sampling(root, runtime, native_build, tmp_path, case["max_pixel_atol"], case["max_pixel_rtol"])
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    with evidence_stage("reference"):
        pipe = ErnieImagePipeline.from_pretrained(root, torch_dtype=torch.float32).to("cuda")
        pipe.set_progress_bar_config(disable=True)
        check_native_inputs(root, native_build, tmp_path, pipe.tokenizer)
        expected = []
        with (
            torch.inference_mode(),
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH),
        ):
            for request in case["requests"]:
                image = pipe(
                    request["prompt"],
                    negative_prompt=request["negative_prompt"],
                    height=MANIFEST["image_height"],
                    width=MANIFEST["image_width"],
                    num_inference_steps=request["num_steps"],
                    guidance_scale=request["guidance_scale"],
                    generator=torch.Generator(device="cpu").manual_seed(request["seed"]),
                    use_pe=False,
                    output_type="np",
                ).images[0]
                expected.append(image)
        assert np.array_equal(expected[0], expected[-1])
        assert not np.array_equal(expected[0], expected[1])
        del pipe
        gc.collect()
        torch.cuda.empty_cache()
    record_evidence("reference", [image.tolist() for image in expected])
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                image_height=MANIFEST["image_height"],
                image_width=MANIFEST["image_width"],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(case["requests"]))
    with evidence_stage("native"):
        command = [str(native_build / "ernie_image_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    assert len(actual) == len(expected)
    assert actual[0] == actual[-1]
    for pixels, reference in zip(actual, expected):
        image = np.asarray(pixels, dtype=np.float32).reshape(64, 64, 3)
        assert np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1
        np.testing.assert_allclose(
            image, reference, atol=case["max_pixel_atol"], rtol=case["max_pixel_rtol"]
        )
    with evidence_stage("cli"):
        output = tmp_path / "output.png"
        request = case["requests"][0]
        command = [
            str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
            "generate-image",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            request["prompt"],
            "--height",
            "64",
            "--width",
            "64",
            "--num-steps",
            str(request["num_steps"]),
            "--seed",
            str(request["seed"]),
            "--guidance-scale",
            str(request["guidance_scale"]),
            "--output",
            str(output),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        pixels = np.asarray(Image.open(output).convert("RGB"), np.float32) / 255
        np.testing.assert_allclose(
            pixels, expected[0], atol=1 / 255 + case["max_pixel_atol"], rtol=0
        )
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)
