# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned five-frame video pipeline (bf16 and fp32 builds) through native Task and CLI frames."""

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
# The fp32 manifest names the checkpoint; every manifest pins the same one.
MANIFEST = next(m for m in MANIFESTS if m["name"] == "fast-hunyuan")
assert all(
    (m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
    for m in MANIFESTS
)
CASES = {case["name"]: case for manifest in MANIFESTS for case in manifest["testcases"]}
CASE_MANIFEST = {case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]}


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
    for case in CASES.values():
        owners = {"hunyuan_video", CASE_MANIFEST[case["name"]]["name"], case["name"]}
        if models and not models.intersection(owners):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Hunyuan Video E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_HUNYUAN_VIDEO_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def check_tokenizers(root, native_build, tmp_path):
    from transformers import LlamaTokenizerFast, CLIPTokenizer
    from diffusers.pipelines.hunyuan_video.pipeline_hunyuan_video import DEFAULT_PROMPT_TEMPLATE
    from families.hunyuan_video.tokenizers import descriptions

    assert MANIFEST["trust_remote_code"] is False
    texts = [
        "A red ball bounces.",
        "",
        "  HELLO\t world  ",
        "we're going\r\nhome",
        "&amp; A &lt; B",
        "A &#x26; B",
        "A &#59; &#x3B; &#65; B",
        "<b>A &amp;amp; B</b>",
        "&amp;amp;amp; cool",
        "he's I'd THEY'LL",
        "<|endoftext|>hello",
        "<|start_header_id|>user<|end_header_id|>",
        "5>3",
        "1234567890123",
        "a\nb\nc",
        "rock & roll",
        "&#65;&#x42; &quot;cool&quot;",
        "<b>one</b>\n&amp; two",
        "<|endoftext|>&amp; two",
        "&ampnot; &amp",
    ]
    paths = []
    for name, value in zip(("llama", "clip", "entities"), descriptions(root), strict=True):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(value))
        paths.append(str(path))
    inputs = tmp_path / "texts.json"
    inputs.write_text(json.dumps(texts))
    paths.append(str(inputs))
    result = subprocess.run(
        [str(native_build / "hunyuan_video_tokenizer"), *paths],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    a = LlamaTokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
    b = CLIPTokenizer.from_pretrained(root / "tokenizer_2", local_files_only=True)
    expected = [
        dict(
            llama=a(DEFAULT_PROMPT_TEMPLATE["template"].format(text)).input_ids, clip=b.encode(text)
        )
        for text in texts
    ]
    assert json.loads(result.stdout) == expected


def reference(root, case, initial, tmp_path):
    import torch
    import diffusers
    import transformers
    import ftfy
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from diffusers import HunyuanVideoPipeline
    from diffusers.pipelines.hunyuan_video.pipeline_hunyuan_video import DEFAULT_PROMPT_TEMPLATE

    assert diffusers.__version__ == MANIFEST["diffusers_version"]
    assert transformers.__version__ == MANIFEST["transformers_version"]
    assert ftfy.__version__ == MANIFEST["ftfy_version"]
    assert MANIFEST["trust_remote_code"] is False
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    pipe = HunyuanVideoPipeline.from_pretrained(
        root, torch_dtype=torch.float32, local_files_only=True
    ).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for name in ("text_encoder", "text_encoder_2", "transformer", "vae"):
        assert all(p.dtype == torch.float32 for p in getattr(pipe, name).parameters())
    results = []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for i, prompt in enumerate(case["prompts"]):
            assert (
                len(pipe.tokenizer(DEFAULT_PROMPT_TEMPLATE["template"].format(prompt)).input_ids)
                <= 111
            )
            output = pipe(
                prompt=prompt,
                height=MANIFEST["image_height"],
                width=MANIFEST["image_width"],
                num_frames=MANIFEST["video_num_frames"],
                num_inference_steps=case["steps"][i],
                guidance_scale=case["guidance_scales"][i],
                max_sequence_length=MANIFEST["max_sequence_length"],
                latents=torch.from_numpy(initial[i]).cuda(),
                output_type="np",
            )
            frames = np.asarray(output.frames, dtype=np.float32)[0].copy()
            assert (
                frames.shape == (5, 64, 64, 3)
                and np.isfinite(frames).all()
                and float(frames.std()) > 0.01
            )
            path = tmp_path / f"reference-{i}.f32"
            frames.tofile(path)
            results.append(str(path))
    del pipe, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def check_small_math():
    from families.hunyuan_video.tests.text_check import check_text
    from families.hunyuan_video.tests.transformer_check import check_transformer
    from families.hunyuan_video.tests.vae_check import check_vae

    check_text()
    check_transformer()
    check_vae()


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image

    case, manifest = CASES[case_name], CASE_MANIFEST[case_name]
    assert case["reference_precision"] == "fp32"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "hunyuan_video"
    assert (runtime / "libtrtmc_model_hunyuan_video.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = [
        "cmake", "--build", str(native_build), "--target",
        "hunyuan_video_tokenizer", "hunyuan_video_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    with evidence_stage("reference_math"):
        check_small_math()
    with evidence_stage("tokenizer"):
        check_tokenizers(root, native_build, tmp_path)
    initial = [
        np.random.default_rng(seed).standard_normal((1, 16, 2, 8, 8)).astype(np.float32)
        for seed in case["seeds"]
    ]
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, case, initial, tmp_path)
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
                video_num_frames=manifest["video_num_frames"],
                quantization=manifest.get("quantization"),
            )
        )
    requests = []
    for i, prompt in enumerate(case["prompts"]):
        path = tmp_path / f"initial-{i}.f32"
        initial[i].tofile(path)
        requests.append(
            dict(
                prompt=prompt,
                steps=case["steps"][i],
                guidance_scale=case["guidance_scales"][i],
                initial_file=str(path),
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [
            str(native_build / "hunyuan_video_e2e"),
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
    for item, path in zip(actual, expected, strict=True):
        assert (item["height"], item["width"], item["channels"], item["num_frames"]) == (
            64,
            64,
            3,
            5,
        )
        frames = np.fromfile(tmp_path / item["file"], np.float32)
        ref = np.fromfile(path, np.float32)
        assert frames.shape == ref.shape == (5 * 64 * 64 * 3,) and np.isfinite(frames).all()
        print(f"{case_name}: largest pixel error {float(np.abs(frames - ref).max()):.4g}")
        np.testing.assert_allclose(frames, ref, atol=case["pixel_atol"], rtol=case["pixel_rtol"])
        if "pixel_mean_atol" in case:
            # Reduced-precision cases also bound the average error, which a
            # per-pixel bound alone would not catch.
            mean_error = float(np.abs(frames - ref).mean())
            print(f"{case_name}: mean pixel error {mean_error:.4g}")
            assert mean_error <= case["pixel_mean_atol"], (mean_error, case["pixel_mean_atol"])
        observed.append(frames)
    np.testing.assert_array_equal(observed[0], observed[-1])
    with evidence_stage("cli"):
        directory = tmp_path / "video"
        command = [
            os.environ["TRTMC_BINARY"],
            "generate-video",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompts"][0],
            "--initial-latents-raw",
            requests[0]["initial_file"],
            "--num-steps",
            str(case["steps"][0]),
            "--guidance-scale",
            str(case["guidance_scales"][0]),
            "--height",
            "64",
            "--width",
            "64",
            "--seed",
            "337",
            "--output",
            str(directory),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        metadata = json.loads(result.stdout.strip().splitlines()[-1])
        assert metadata["height"] == metadata["width"] == 64 and len(metadata["frames"]) == 5
        frames = np.stack(
            [
                np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / np.float32(255)
                for path in metadata["frames"]
            ]
        )
        assert frames.shape == (5, 64, 64, 3)
        np.testing.assert_allclose(
            frames.reshape(-1),
            np.fromfile(expected[0], np.float32),
            atol=case["pixel_atol"] + 1 / 255,
            rtol=case["pixel_rtol"],
        )
        np.testing.assert_allclose(frames.reshape(-1), observed[0], atol=1 / 255, rtol=0)
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
