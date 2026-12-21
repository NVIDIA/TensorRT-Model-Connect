# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned checkpoint through the native ordered-video Task and command line."""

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

MANIFEST = json.loads((Path(__file__).parent / "manifests/llava-next-video-7b.json").read_text())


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
        if models and not models.intersection({"llava_next_video", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = (
            [] if selected else [pytest.mark.skip(reason="select LLaVA-NeXT-Video E2E explicitly")]
        )
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_LLAVA_NEXT_VIDEO_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures():
    from PIL import Image

    image = np.asarray(
        Image.open(Path(__file__).parent / "data/test_img.jpeg").convert("RGB").resize((336, 336))
    ).copy()
    y, x = np.meshgrid(np.arange(336), np.arange(336), indexing="ij")
    checker = np.stack(
        [((x // 19 + y // 19) % 2) * 220 + 16, (x * 3) % 256, (y * 2) % 256], -1
    ).astype(np.uint8)
    video = np.stack([image, image[:, ::-1]])
    return [video, video[::-1].copy(), np.stack([checker, checker[:, ::-1]]), video.copy()]


def chat_text(processor, prompt):
    return processor.apply_chat_template(
        [dict(role="user", content=[dict(type="video"), dict(type="text", text=prompt)])],
        tokenize=False,
        add_generation_prompt=True,
    )


def check_inputs(root, native_build, tmp_path, processor, videos):
    from families.llava_next_video.model import tokenizer_model

    prompts = [
        "Describe the video.",
        "",
        "  hello  world  ",
        "Café café 中文 한국어 K",
        "Hello\nworld\t!",
        "I don't know .",
        "<s> hi </s>",
        "<unk>",
        "▁ hello",
    ]
    decoded = [processor.tokenizer.encode(text, add_special_tokens=False) for text in prompts]
    decoded.extend(([229, 68], [232, 146, 174]))
    model = tmp_path / "tokenizer.model"
    model.write_bytes(tokenizer_model(root))
    inputs = tmp_path / "tokenizer-inputs.json"
    inputs.write_text(json.dumps(dict(prompts=prompts, decode=decoded), ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "llava_next_video_tokenizer"), str(model), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    actual = json.loads(result.stdout)
    for i, prompt in enumerate(prompts):
        expected = processor(
            text=chat_text(processor, prompt), videos=videos[0], return_tensors="np"
        )["input_ids"][0].tolist()
        assert actual["ids"][i] == expected, prompt
    assert actual["decoded"] == [
        processor.tokenizer.decode(ids, skip_special_tokens=True) for ids in decoded
    ]
    for i, video in enumerate(videos[:3]):
        expected = processor.video_processor(videos=video, return_tensors="np")[
            "pixel_values_videos"
        ]
        for format_name in ("u8", "f32"):
            source, destination = (
                tmp_path / f"pre-{i}.{format_name}",
                tmp_path / f"pre-{i}-{format_name}.out",
            )
            (video if format_name == "u8" else video.astype(np.float32) / np.float32(255)).tofile(
                source
            )
            subprocess.run(
                [
                    str(native_build / "llava_next_video_preprocess"),
                    str(source),
                    format_name,
                    str(destination),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            values = np.fromfile(destination, np.float32).reshape(expected.shape)
            np.testing.assert_allclose(values, expected, atol=2e-6, rtol=2e-6)


def reference(root, videos, case, processor):
    import torch
    from transformers import LlavaNextVideoForConditionalGeneration

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = LlavaNextVideoForConditionalGeneration.from_pretrained(
        root,
        dtype=torch.float32,
        attn_implementation="eager",
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for video, prompt in zip(videos, case["prompts"]):
            inputs = processor(
                videos=video, text=chat_text(processor, prompt), return_tensors="pt"
            ).to("cuda")
            output = model.generate(
                **inputs, use_cache=False, do_sample=False, max_new_tokens=case["max_new_tokens"]
            )
            generated = output[0, inputs.input_ids.shape[1] :].tolist()
            results.append(
                dict(
                    token_ids=generated,
                    text=processor.tokenizer.decode(generated, skip_special_tokens=True),
                )
            )
    del model, inputs, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    from PIL import Image
    from transformers import LlavaNextVideoProcessor
    from families.llava_next_video.tests.math_check import check_stages

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    check_stages()
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    helpers = ("llava_next_video_e2e", "llava_next_video_preprocess", "llava_next_video_tokenizer")
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        helper_build = ["cmake", "--build", str(native_build), "--target", "llava_next_video_e2e"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": helper_build})
            subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ.get("TRTMC_BINARY", native_build / "trtmc")).resolve()
    for helper in (binary, *(native_build / target for target in helpers)):
        assert helper.is_file() and os.access(helper, os.X_OK), f"missing native executable: {helper}"
    assert resolve_family(load_model_metadata(root))[0] == "llava_next_video"
    assert (runtime / "libtrtmc_model_llava_next_video.so").is_file()
    processor = LlavaNextVideoProcessor.from_pretrained(root, trust_remote_code=False)
    videos = fixtures()
    assert case["prompt"] == case["prompts"][2]
    assert case["num_frames"] == len(videos[2])
    pair = [case["image_path"], "data/checker-flipped.png"]
    for frame, relative in zip(videos[2], pair, strict=True):
        with Image.open(Path(__file__).parent / relative) as sample:
            np.testing.assert_array_equal(frame, np.asarray(sample.convert("RGB")))
    check_inputs(root, native_build, tmp_path, processor, videos)
    record_evidence("inputs", dict(manifest=MANIFEST, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, videos, case, processor)
    assert expected[0] == expected[-1] and all(item["token_ids"] for item in expected)
    record_evidence("reference", expected)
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
                video_num_frames=MANIFEST["video_num_frames"],
                image_height=MANIFEST["image_height"],
                image_width=MANIFEST["image_width"],
            )
        )
    requests = []
    for i, (video, prompt) in enumerate(zip(videos, case["prompts"])):
        files = []
        for f, frame in enumerate(video):
            path = tmp_path / f"video-{i}-frame-{f}.u8"
            frame.tofile(path)
            files.append(str(path))
        requests.append(
            dict(
                files=files,
                format=["u8", "f32", "mixed", "f32"][i],
                prompt=prompt,
                max_new_tokens=case["max_new_tokens"],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native_build / "llava_next_video_e2e"), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert actual == expected
    paths = []
    for f, frame in enumerate(videos[0]):
        path = tmp_path / f"frame-{f}.png"
        Image.fromarray(frame).save(path)
        paths.extend(["--frame", str(path)])
    with evidence_stage("cli"):
        command = [
            str(binary),
            "describe-video",
            str(bundle),
            "--runtime-root",
            str(runtime),
            *paths,
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == expected[0]["text"] and cli["token_ids"] == expected[0]["token_ids"]
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
