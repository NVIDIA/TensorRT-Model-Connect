# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned modular image pipeline through native TensorRT and command-line PNG."""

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

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Every manifest pins the same checkpoint and reference Diffusers version.
MANIFEST = MANIFESTS[0]
assert all(
    (m["hf_id"], m["hf_revision"], m["diffusers_version"])
    == (MANIFEST["hf_id"], MANIFEST["hf_revision"], MANIFEST["diffusers_version"])
    for m in MANIFESTS
)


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
    for name, (manifest, case) in CASES.items():
        if models and not models.intersection({"anima", manifest["name"], name}):
            continue
        if cases and name not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Anima E2E explicitly")]
        parameters.append(pytest.param(name, id=name, marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_ANIMA_MODEL_DIR"):
        return Path(path), {
            "source": "local_override",
            "expected_hf_id": MANIFEST["hf_id"],
            "expected_hf_revision": MANIFEST["hf_revision"],
        }
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
    )
    return Path(root), {
        "source": "hub_snapshot",
        "hf_id": MANIFEST["hf_id"],
        "hf_revision": MANIFEST["hf_revision"],
    }


def check_tokenizers(root, native_build, tmp_path):
    from transformers import AutoTokenizer

    texts = [
        "a red house",
        "",
        "  hello   world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "a <extra_id_0> red house",
        "<pad> </s> <unk>",
        "<|endoftext|>hello",
        "▁ hello",
        "K\u0301▁",
        "🫠🫠 hello",
        "K\u0301　<extra_id_1> red house",
        "1234567?!  (blue)",
    ]
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    command = [
        str(native_build / "anima_tokenizer"),
        str(root / "tokenizer/tokenizer.json"),
        str(root / "t5_tokenizer/tokenizer.json"),
        str(inputs),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=60)
    actual = json.loads(result.stdout)
    for name, subfolder in (("qwen", "tokenizer"), ("t5", "t5_tokenizer")):
        tokenizer = AutoTokenizer.from_pretrained(
            root / subfolder, trust_remote_code=False, local_files_only=True
        )
        assert actual[name] == [tokenizer.encode(text) for text in texts]


def reference(root, case, inputs, initial, tmp_path):
    import torch
    import diffusers
    from diffusers import ModularPipeline
    from torch.nn.attention import sdpa_kernel, SDPBackend

    assert diffusers.__version__ == MANIFEST["diffusers_version"]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = ModularPipeline.from_pretrained(root)
    pipe.load_components(dtype=torch.float32)
    assert pipe.guider.config.guidance_scale == case["guidance_scale"]
    pipe.to("cuda")
    results = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for i, data in enumerate(inputs):
            output = pipe(
                prompt=data["prompt"],
                negative_prompt=data["negative_prompt"],
                height=MANIFEST["image_height"],
                width=MANIFEST["image_width"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                num_inference_steps=data["num_steps"],
                latents=torch.from_numpy(initial[i]).cuda(),
                output_type="np",
            )
            image = output.images[0].copy()
            assert image.shape == (64, 64, 3) and np.isfinite(image).all()
            path = tmp_path / f"reference-{i}.f32"
            image.astype(np.float32).tofile(path)
            results.append(str(path))
    del pipe, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from families.anima.tests.math_check import (
        check_stages,
        check_vae,
        check_step_and_latent_transform,
    )

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    check_stages()
    check_vae()
    check_step_and_latent_transform()
    root, checkpoint_identity = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    assert resolve_family(load_model_metadata(root))[0] == "anima"
    assert (runtime / "libtrtmc_model_anima.so").is_file()
    check_tokenizers(root, native_build, tmp_path)
    inputs = [
        {"prompt": case["test_prompt"], "negative_prompt": case["negative_prompt"],
         "num_steps": case["num_steps"], "seed": case["seed"]},
        *case["additional_inputs"],
    ]
    initial = [
        np.random.default_rng(seed).standard_normal((1, 16, 1, 8, 8), dtype=np.float32)
        for seed in (item["seed"] for item in inputs)
    ]
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), **checkpoint_identity),
    )
    with evidence_stage("reference"):
        expected = reference(root, case, inputs, initial, tmp_path)
    np.testing.assert_array_equal(
        np.fromfile(expected[0], np.float32), np.fromfile(expected[-1], np.float32)
    )
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                image_height=manifest["image_height"],
                image_width=manifest["image_width"],
            )
        )
    requests = []
    for i, data in enumerate(inputs):
        path = tmp_path / f"initial-{i}.f32"
        initial[i].tofile(path)
        requests.append(
            dict(
                prompt=data["prompt"],
                negative_prompt=data["negative_prompt"],
                steps=data["num_steps"],
                guidance_scale=case["guidance_scale"],
                initial_file=str(path),
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [
            str(native_build / "test_anima_sdk_cpp"),
            str(bundle),
            str(runtime),
            str(inputs),
            str(tmp_path),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected)
    observed = []
    for item, path in zip(actual, expected):
        assert (
            item["height"] == 64
            and item["width"] == 64
            and item["channels"] == 3
            and item["num_frames"] == 1
        )
        image = np.fromfile(tmp_path / item["file"], np.float32)
        ref = np.fromfile(path, np.float32)
        assert image.shape == ref.shape == (64 * 64 * 3,)
        assert np.isfinite(image).all()
        if "pixel_atol" in case:
            np.testing.assert_allclose(image, ref, atol=case["pixel_atol"], rtol=case["pixel_rtol"])
        else:
            # 16-bit builds: bound the image distance to the FP32 reference.
            error = np.abs(image - ref)
            psnr = 10 * np.log10(1 / max(float(np.mean(error**2)), 1e-12))
            assert error.mean() <= case["max_mean_abs_error"], (error.mean(), psnr)
            assert psnr >= case["min_psnr_db"], (error.mean(), psnr)
        observed.append(image)
    np.testing.assert_array_equal(observed[0], observed[-1])
    with evidence_stage("cli"):
        output = tmp_path / "image.png"
        command = [
            str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
            "generate-image",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["test_prompt"],
            "--initial-latents-raw",
            requests[0]["initial_file"],
            "--num-steps",
            str(case["num_steps"]),
            "--guidance-scale",
            str(case["guidance_scale"]),
            "--height",
            "64",
            "--width",
            "64",
            "--output",
            str(output),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        json.loads(result.stdout.strip().splitlines()[-1])
        with Image.open(output) as png:
            assert png.format == "PNG" and png.mode == "RGB"
            image = np.asarray(png, dtype=np.float32) / np.float32(255)
        assert image.shape == (64, 64, 3)
        if "pixel_atol" in case:
            np.testing.assert_allclose(
                image.reshape(-1),
                np.fromfile(expected[0], np.float32),
                atol=case["pixel_atol"] + 1 / 255,
                rtol=case["pixel_rtol"],
            )
        else:
            # The CLI runs the same engines as the replay above; allow PNG rounding.
            np.testing.assert_allclose(image.reshape(-1), observed[0], atol=1 / 255 + 1e-6, rtol=0)
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
