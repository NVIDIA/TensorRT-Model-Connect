# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the public native Task and the independent Transformers reference.

An unquantized bundle must reproduce the Transformers FP32 greedy tokens exactly. An FP8 bundle
(``quantization`` in its manifest) must give the expected answer, and the Transformers FP32
model, forced through the native tokens of the answer and of a one-sentence description, must
rank every native token within ``max_logit_gap`` of its top logit and agree with at least
``min_top1_agreement`` of them: FP8 may leave the FP32 text after a near tie, but not for a
clearly worse token.
"""

from __future__ import annotations

import json
import os
import subprocess
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path

import pytest

from families.llava_onevision.tests.tokenizer_parity import check_tokenizer
from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
FAMILY = "llava_onevision"
MAX_NEW_TOKENS = 8
ALL_MANIFESTS = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
}
MANIFESTS = {name: manifest for name, manifest in ALL_MANIFESTS.items() if not manifest.get("quantization")}
FP8_MANIFESTS = {
    name: manifest for name, manifest in ALL_MANIFESTS.items() if manifest.get("quantization") == "fp8"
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
            line.strip() for line in Path(names_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _list_option(config, "--e2e-testcase")
    if cases and not families:
        all_cases = {
            item.callspec.params.get("case_name") for item in request.session.items
            if hasattr(item, "callspec")
            and item.originalname.startswith("test_") and item.originalname.endswith("e2e")
        }
        if cases - all_cases:
            pytest.fail(f"Requested testcases were not collected: {sorted(cases - all_cases)}")
    if families and not families.intersection({FAMILY, *ALL_MANIFESTS}):
        pytest.skip("Another model family was selected")
    eligible = (
        set(ALL_MANIFESTS) if not families or FAMILY in families else families.intersection(ALL_MANIFESTS)
    )
    if cases:
        eligible &= cases
    if families and not eligible:
        pytest.fail("No LLaVA-OneVision case matches both selectors")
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


def _inputs(case, directory, *, video):
    from PIL import Image, ImageDraw

    if not video:
        return [ROOT / case["test_image"]]
    frames = []
    for index in range(4):
        image = Image.new("RGB", (640, 360), "white")
        start = 40 + index * 110
        ImageDraw.Draw(image).rectangle((start, 95, start + 150, 245), fill="red")
        frame = directory / f"frame-{index}.png"
        image.save(frame)
        frames.append(frame)
    return frames


def _run_native(runtime, bundle, directory, input_images, prompt, *, video, max_new_tokens=MAX_NEW_TOKENS,
                check_rejection=True):
    from PIL import Image

    files = []
    for index, path in enumerate(input_images):
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            raw = directory / f"input-{index}.rgb"
            raw.write_bytes(rgb.tobytes())
            files.append({"path": str(raw), "height": rgb.height, "width": rgb.width})
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    runner = build_dir / "families" / FAMILY / "llava_onevision_inference_test"
    assert runner.is_file(), f"Build owning test driver: {runner}"
    source = directory / "request.json"
    destination = directory / "result.json"
    payload = {"files": files, "prompt": prompt, "video": video, "max_new_tokens": max_new_tokens}
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(runtime) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    command = [runner, bundle, runtime, source, destination]

    if check_rejection:
        # A reserved text marker would fail during prompt preparation. The sampling
        # error must win with valid media, before prompt handling or any forward call.
        source.write_text(json.dumps({**payload, "prompt": "<image>", "top_p": 0.0}), encoding="utf-8")
        rejected = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=300, env=env, check=False)
        assert rejected.returncode == 1, rejected.stderr
        assert "0 < top_p <= 1" in rejected.stderr, rejected.stderr
        assert not destination.exists()
    elif destination.exists():
        destination.unlink()

    source.write_text(json.dumps(payload), encoding="utf-8")
    result = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=300, env=env, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(destination.read_text(encoding="utf-8"))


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


def _reference(checkpoint, input_images, prompt, *, video, device="cuda", forced=None):
    """Transformers FP32 greedy ids and text of ``prompt``.

    ``forced`` maps a name to ``(prompt, native ids)``: the result then also has, for each, the
    logit gap of every native token (top logit minus its logit, the model forced through the
    preceding native tokens) and whether it is the top token.
    """
    import numpy as np
    import torch
    from PIL import Image
    from transformers import (
        AutoTokenizer,
        LlavaOnevisionForConditionalGeneration,
        LlavaOnevisionImageProcessor,
        LlavaOnevisionProcessor,
        LlavaOnevisionVideoProcessor,
    )

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    image_processor = LlavaOnevisionImageProcessor.from_pretrained(checkpoint, local_files_only=True)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    vision = config["vision_config"]
    chat_template = json.loads((checkpoint / "chat_template.json").read_text(encoding="utf-8"))
    processor = LlavaOnevisionProcessor(
        image_processor=image_processor, tokenizer=tokenizer,
        video_processor=LlavaOnevisionVideoProcessor.from_pretrained(checkpoint, local_files_only=True),
        chat_template=chat_template["chat_template"],
        num_image_tokens=(vision["image_size"] // vision["patch_size"]) ** 2,
        vision_feature_select_strategy=config["vision_feature_select_strategy"],
        vision_aspect_ratio=config["vision_aspect_ratio"],
    )
    images = []
    for path in input_images:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    label = "video" if video else "image"
    content = [{"type": label}] * (1 if video else len(images))
    content.append({"type": "text", "text": prompt})
    media = {"videos": [np.stack([np.asarray(image) for image in images])]} if video else {"images": images}

    def prepare(question):
        text = processor.apply_chat_template(
            [{"role": "user", "content": [*content[:-1], {"type": "text", "text": question}]}],
            tokenize=False, add_generation_prompt=True)
        return processor(text=text, **media, return_tensors="pt").to(device)

    inputs = prepare(prompt)
    with torch.inference_mode(), _fp32_reference(torch):
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        ).eval().to(device)
        output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        result = {"reference_ids": ids, "reference_text": tokenizer.decode(ids, skip_special_tokens=True)}
        for name, (question, tokens) in (forced or {}).items():
            forced_inputs = prepare(question)
            length = forced_inputs.input_ids.shape[1]
            sequence = torch.cat(
                [forced_inputs.input_ids, torch.tensor([tokens], device=device)], dim=1)
            extra = {key: value for key, value in forced_inputs.items()
                     if key not in ("input_ids", "attention_mask")}
            logits = model(input_ids=sequence, attention_mask=torch.ones_like(sequence),
                           **extra).logits[0, length - 1:length - 1 + len(tokens)].float()
            chosen = logits.gather(1, torch.tensor(tokens, device=device)[:, None])[:, 0]
            result[name] = {
                "gaps": (logits.max(-1).values - chosen).tolist(),
                "top1": (logits.argmax(-1) == torch.tensor(tokens, device=device)).tolist(),
            }
    return result


def _record_comparison(directory, actual, reference, expected_answer):
    native_path, reference_path = directory / "native.json", directory / "reference.json"
    for path, result in ((native_path, actual), (reference_path, reference)):
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    native_ids, reference_ids = actual["token_ids"], reference["reference_ids"]
    native_answer = actual["text"].strip().removesuffix(".").casefold() == expected_answer
    reference_answer = reference["reference_text"].strip().removesuffix(".").casefold() == expected_answer
    mismatches = sum(left != right for left, right in zip_longest(native_ids, reference_ids))
    record_evidence("reference_comparison", {
        "label": "Greedy generation from the recorded media",
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [{
            "name": "token_mismatches",
            "label": "Generated token mismatches",
            "scope": "independent_reference",
            "actual": mismatches,
            "operator": "==",
            "expected": 0,
            "passed": mismatches == 0,
        }, *[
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
        ]],
    })
    assert native_ids and reference_ids
    assert native_answer and reference_answer, (actual["text"], reference["reference_text"], expected_answer)
    assert native_ids == reference_ids


@pytest.mark.gpu
@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", sorted(MANIFESTS))
def test_e2e(case_name, request, tmp_path):
    _check_selection(request, case_name)
    manifest = MANIFESTS[case_name]
    case, = manifest["testcases"]
    assert case["reference_backend"] == "hf_transformers"
    assert case["oracle"] == "token_exact" and case["reference_precision"] == "fp32"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    checkpoint = _checkpoint(manifest)
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    probe = build_dir / "families" / FAMILY / "llava_onevision_tokenizer_probe"
    check_tokenizer(probe, checkpoint / "tokenizer.json")
    video = manifest["task"] == "video_text_to_text"
    paths = _inputs(case, tmp_path, video=video)
    prompt = case["prompt"]
    media = ({"frames": paths} if video else {"image": paths[0]})
    record_evidence("inputs", {"prompt": prompt, **media})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=checkpoint, output_path=bundle, family=FAMILY, task=manifest["task"],
            precision=manifest["precision"], tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
        ))
    with evidence_stage("native"):
        actual = _run_native(runtime, bundle, tmp_path, paths, prompt, video=video)
        record_evidence("native", actual)
    with evidence_stage("reference"):
        reference = _reference(checkpoint, paths, prompt, video=video)
        record_evidence("reference", reference)
    _record_comparison(tmp_path, actual, reference, case["expected_answer"])


def _answer_matches(text, expected_answer):
    return text.strip().removesuffix(".").casefold() == expected_answer


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", sorted(FP8_MANIFESTS))
def test_fp8_e2e(case_name, request, tmp_path):
    _check_selection(request, case_name)
    manifest = FP8_MANIFESTS[case_name]
    case, = manifest["testcases"]
    assert case["reference_backend"] == "hf_transformers" and case["reference_precision"] == "fp32"
    assert case["oracle"] == "near_tie"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    checkpoint = _checkpoint(manifest)
    video = manifest["task"] == "video_text_to_text"
    paths = _inputs(case, tmp_path, video=video)
    prompt, description = case["prompt"], case["description_prompt"]
    record_evidence("inputs", {"prompt": prompt, "description_prompt": description, "media": paths})
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=checkpoint, output_path=bundle, family=FAMILY, task=manifest["task"],
            precision=manifest["precision"], quantization=manifest["quantization"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
        ))
    with evidence_stage("native"):
        answer = _run_native(runtime, bundle, tmp_path, paths, prompt, video=video)
        described = _run_native(runtime, bundle, tmp_path, paths, description, video=video,
                                max_new_tokens=case["description_tokens"], check_rejection=False)
        record_evidence("native", {"answer": answer, "description": described})
    with evidence_stage("reference"):
        reference = _reference(checkpoint, paths, prompt, video=video, forced={
            "answer": (prompt, answer["token_ids"]), "description": (description, described["token_ids"]),
        })
        record_evidence("reference", reference)
    gaps = reference["answer"]["gaps"] + reference["description"]["gaps"]
    top1 = reference["answer"]["top1"] + reference["description"]["top1"]
    agreement = sum(top1) / len(top1)
    checks = [
        {"name": "native_answer", "label": "Native answer matches the input", "scope": "contract",
         "actual": answer["text"], "operator": "==", "expected": case["expected_answer"],
         "passed": _answer_matches(answer["text"], case["expected_answer"])},
        {"name": "max_logit_gap", "label": "Largest FP32 top logit minus native-token logit",
         "scope": "independent_reference", "actual": max(gaps), "operator": "<=",
         "expected": case["max_logit_gap"], "passed": max(gaps) <= case["max_logit_gap"]},
        {"name": "top1_agreement", "label": "Native tokens that are the FP32 top token",
         "scope": "independent_reference", "actual": agreement, "operator": ">=",
         "expected": case["min_top1_agreement"], "passed": agreement >= case["min_top1_agreement"]},
    ]
    record_evidence("reference_comparison", {
        "label": "FP8 answer and teacher-forced description against the FP32 model",
        "scope": "independent_reference", "enforced": True, "checks": checks,
    })
    print(f"{FAMILY} {case_name}: answer {answer['text']!r}, max logit gap {max(gaps):.3f}, "
          f"top-1 agreement {agreement:.3f} over {len(top1)} tokens, description {described['text']!r}")
    assert answer["token_ids"] and described["token_ids"]
    failed = [check for check in checks if not check["passed"]]
    assert not failed, failed
