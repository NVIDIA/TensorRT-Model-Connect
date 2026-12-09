# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end validation for Video-LLaVA against Hugging Face Transformers."""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path

import pytest

from families.video_llava.tests.media_parity import check_media
from families.video_llava.tests.tokenizer_parity import check_tokenizer
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
FAMILY = "video_llava"
MAX_NEW_TOKENS = 8
MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}


def _list_option(config, name):
    return {
        item.strip()
        for value in config.getoption(name, default=[]) or []
        for item in value.split(",")
        if item.strip()
    }


def _check_selection(request, name):
    config = request.config
    families = _list_option(config, "--e2e-model")
    names_file = config.getoption("--e2e-models-file", default=None)
    if names_file:
        families.update(
            line.strip()
            for line in Path(names_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _list_option(config, "--e2e-testcase")
    if cases and not families:
        all_cases = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and item.originalname.startswith("test_")
            and item.originalname.endswith("e2e")
        }
        if cases - all_cases:
            pytest.fail(f"Requested testcases were not collected: {sorted(cases - all_cases)}")
    if families and not families.intersection({FAMILY, *MANIFESTS}):
        pytest.skip("Another model family was selected")
    eligible = (
        set(MANIFESTS) if not families or FAMILY in families else families.intersection(MANIFESTS)
    )
    if cases:
        eligible &= cases
    if families and not eligible:
        pytest.fail("No Video-LLaVA case matches both selectors")
    if name not in eligible:
        pytest.skip("Another testcase was selected")
    if not families and not cases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Select a real checkpoint testcase explicitly")


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    model = manifest["hf_id"]
    revision = manifest["hf_revision"]
    try:
        return Path(snapshot_download(model, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        if os.environ.get("HF_HUB_OFFLINE") == "1":
            raise
        return Path(snapshot_download(model, revision=revision))


def _make_video_frames(num_frames: int, directory: Path) -> list[Path]:
    from PIL import Image, ImageDraw

    frames = []
    step = 420 // max(num_frames, 1)
    for index in range(num_frames):
        image = Image.new("RGB", (640, 360), "white")
        start = 30 + index * step
        ImageDraw.Draw(image).rectangle((start, 95, start + 150, 245), fill="red")
        frame = directory / f"frame-{index}.png"
        image.save(frame)
        frames.append(frame)
    return frames


def _inputs(case: dict, directory: Path, task: str) -> tuple[list[Path], list[Path]]:
    images = [ROOT / case["test_image"]] if task in ("images_text_to_text", "image_video_text_to_text") else []
    frames = (
        _make_video_frames(int(case.get("num_frames", 8)), directory)
        if task in ("video_text_to_text", "image_video_text_to_text")
        else []
    )
    return images, frames


def _save_raw_rgb(paths: list[Path], directory: Path, prefix: str) -> list[dict]:
    from PIL import Image

    specs = []
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            raw = directory / f"{prefix}-{index}.rgb"
            raw.write_bytes(rgb.tobytes())
            specs.append({"path": str(raw), "height": rgb.height, "width": rgb.width})
    return specs


def _mode_for_task(task: str) -> str:
    return {
        "images_text_to_text": "image",
        "video_text_to_text": "video",
        "image_video_text_to_text": "image_video",
    }[task]


def _run_native(runtime, bundle, directory, image_paths, frame_paths, prompt, task):
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    runner = build_dir / "families" / FAMILY / "video_llava_inference_test"
    c_runner = build_dir / "families" / FAMILY / "video_llava_c_sdk_test"
    assert runner.is_file(), f"Build owning C++ SDK test driver: {runner}"
    assert c_runner.is_file(), f"Build owning C SDK test driver: {c_runner}"

    mode = _mode_for_task(task)
    image_specs = _save_raw_rgb(image_paths, directory, "img")
    frame_specs = _save_raw_rgb(frame_paths, directory, "vid")
    source = directory / "request.json"
    destination = directory / "result.json"
    payload = {
        "mode": mode,
        "prompt": prompt,
        "max_new_tokens": MAX_NEW_TOKENS,
        "images": image_specs,
        "video_frames": frame_specs,
    }
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(runtime) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    command = [str(runner), str(bundle), str(runtime), str(source), str(destination)]

    # Sampling validation must fail before prompt validation or any forward pass.
    source.write_text(json.dumps({**payload, "prompt": "<image>", "top_p": 0.0}), encoding="utf-8")
    rejected = subprocess.run(
        command, capture_output=True, encoding="utf-8", timeout=300, env=env, check=False
    )
    assert rejected.returncode == 1, rejected.stderr
    assert "0 < top_p <= 1" in rejected.stderr, rejected.stderr
    assert not destination.exists()

    source.write_text(json.dumps(payload), encoding="utf-8")
    result = subprocess.run(
        command, capture_output=True, encoding="utf-8", timeout=300, env=env, check=False
    )
    assert result.returncode == 0, result.stderr
    actual = json.loads(destination.read_text(encoding="utf-8"))

    # Prove the public C SDK on the exact loaded bundle and identical media for every task mode.
    c_args = [
        str(c_runner),
        str(bundle),
        str(runtime),
        mode,
        prompt,
        str(len(image_specs)),
    ]
    for spec in (*image_specs, *frame_specs):
        c_args.extend((spec["path"], str(spec["height"]), str(spec["width"])))
    c_proc = subprocess.run(
        c_args,
        capture_output=True,
        encoding="utf-8",
        timeout=300,
        env=env,
        check=False,
    )
    assert c_proc.returncode == 0, c_proc.stderr
    c_result = json.loads(c_proc.stdout)
    assert c_result["token_ids"] == actual["token_ids"], (c_result, actual)
    return actual


@contextmanager
def _fp32_reference(torch):
    matmul_precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(matmul_precision)


def _reference(checkpoint, image_paths, frame_paths, prompt, task, *, precision="bf16", device="cuda"):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import VideoLlavaForConditionalGeneration, VideoLlavaProcessor

    processor = VideoLlavaProcessor.from_pretrained(checkpoint, local_files_only=True)
    images = []
    for path in image_paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    frames = []
    for path in frame_paths:
        with Image.open(path) as image:
            frames.append(image.convert("RGB"))

    markers = "<image>" * len(images) + ("<video>" if frames else "")
    text = f"USER: {markers}\n{prompt} ASSISTANT:"
    media: dict[str, object] = {}
    if images:
        media["images"] = images
    if frames:
        media["videos"] = [np.stack([np.asarray(frame) for frame in frames])]
    inputs = processor(text=text, **media, return_tensors="pt").to(device)
    ref_dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    with torch.inference_mode(), _fp32_reference(torch):
        model = (
            VideoLlavaForConditionalGeneration.from_pretrained(
                checkpoint,
                local_files_only=True,
                dtype=ref_dtype,
                attn_implementation="eager",
            )
            .eval()
            .to(device)
        )
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        ids = output[0, inputs.input_ids.shape[1] :].tolist()
    return {
        "reference_ids": ids,
        "reference_text": processor.tokenizer.decode(ids, skip_special_tokens=True),
    }


def _record_comparison(directory, actual, reference, expected_answer):
    native_path, reference_path = directory / "native.json", directory / "reference.json"
    for path, result in ((native_path, actual), (reference_path, reference)):
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    native_ids, reference_ids = actual["token_ids"], reference["reference_ids"]
    native_answer = actual["text"].strip().removesuffix(".").casefold() == expected_answer
    reference_answer = reference["reference_text"].strip().removesuffix(".").casefold() == expected_answer
    mismatches = sum(left != right for left, right in zip_longest(native_ids, reference_ids))
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy generation from the recorded media",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": "token_mismatches",
                    "label": "Generated token mismatches",
                    "scope": "independent_reference",
                    "actual": mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": mismatches == 0,
                },
                *[
                    {
                        "name": f"{side}_answer",
                        "label": f"{side.capitalize()} answer matches the input",
                        "scope": "contract",
                        "actual": passed,
                        "operator": "==",
                        "expected": True,
                        "passed": passed,
                    }
                    for side, passed in (("native", native_answer), ("reference", reference_answer))
                ],
            ],
        },
    )
    assert native_ids and reference_ids
    assert native_answer and reference_answer, (
        actual["text"],
        reference["reference_text"],
        expected_answer,
    )
    assert native_ids == reference_ids


@pytest.mark.gpu
@covers_variant(precision="bf16")
@pytest.mark.parametrize("case_name", sorted(MANIFESTS))
def test_e2e(case_name, request, tmp_path):
    _check_selection(request, case_name)
    manifest = MANIFESTS[case_name]
    (case,) = manifest["testcases"]
    assert case["reference_backend"] == "hf_transformers"
    assert case["oracle"] == "token_exact"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    checkpoint = _checkpoint(manifest)
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    tok_probe = build_dir / "families" / FAMILY / "video_llava_tokenizer_probe"
    media_probe = build_dir / "families" / FAMILY / "video_llava_media_probe"
    check_tokenizer(tok_probe, checkpoint / "tokenizer.json", check_all_single_ids=True)
    check_media(media_probe, checkpoint, ROOT / "data/test_img.jpeg")

    task = manifest["task"]
    image_paths, frame_paths = _inputs(case, tmp_path, task)
    prompt = case["prompt"]
    evidence_inputs: dict[str, object] = {"prompt": prompt}
    if image_paths:
        evidence_inputs["image"] = image_paths[0]
    if frame_paths:
        evidence_inputs["frames"] = frame_paths
    record_evidence("inputs", evidence_inputs)

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=FAMILY,
                task=task,
                precision=manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
    with evidence_stage("native"):
        actual = _run_native(runtime, bundle, tmp_path, image_paths, frame_paths, prompt, task)
        record_evidence("native", actual)
    with evidence_stage("reference"):
        reference = _reference(
            checkpoint,
            image_paths,
            frame_paths,
            prompt,
            task,
            precision=case["reference_precision"],
        )
        record_evidence("reference", reference)
    _record_comparison(tmp_path, actual, reference, case["expected_answer"])
