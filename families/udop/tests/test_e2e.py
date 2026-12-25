# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Greedy native/reference document question answering with visible OCR fixtures.

Oracles: a case of a manifest without ``logit_margin`` (FP32 bundle) must generate exactly the
FP32 Transformers model's greedy tokens. A case of a manifest with ``logit_margin`` (bf16
bundle, whose rounding can flip a near tie) passes when every generated token is within that
margin of the FP32 model's largest logit given the same inputs and the bundle's own earlier
tokens. Every case must answer with the visible document text.
"""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

_MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
}
# Every manifest builds the same pinned checkpoint, at its own precision.
assert len({(m["hf_id"], m["hf_revision"]) for m in _MANIFESTS.values()}) == 1
_MANIFEST = _MANIFESTS["udop-large"]
_OWNER = {case["name"]: m for m in _MANIFESTS.values() for case in m["testcases"]}
_CASES = {case["name"]: case for m in _MANIFESTS.values() for case in m["testcases"]}
assert len(_CASES) == len(_OWNER) == sum(len(m["testcases"]) for m in _MANIFESTS.values())


def _filters(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in str(value).split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _filters(config, "--e2e-model")
    case_filter = _filters(config, "--e2e-testcase")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    family_named = "udop" in models
    selected = [
        case
        for case in _CASES
        if (family_named or not models or case in models or _OWNER[case]["name"] in models)
        and (not case_filter or case in case_filter)
    ]
    if not models and not case_filter:
        selected = [
            pytest.param(case, marks=pytest.mark.skip(reason="select an E2E case explicitly"))
            for case in selected
        ]
    elif not selected and (
        family_named
        or bool(models & (_CASES.keys() | _MANIFESTS.keys()))
        or bool(case_filter & _CASES.keys())
    ):
        raise pytest.UsageError("UDOP model and testcase filters do not select a common case")
    elif not selected and case_filter and not models:
        selected = [pytest.param(None, id="unmatched-udop-selection")]
    metafunc.parametrize("case_name", selected)


def _required_path(key):
    value = os.environ.get(key)
    assert value, f"selected UDOP E2E requires {key}"
    path = Path(value)
    assert path.exists(), f"selected UDOP E2E path does not exist: {path}"
    return path


@pytest.fixture(scope="module")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            _MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="module")
def bundles(checkpoint, tmp_path_factory):
    built = {}

    def bundle(manifest):
        """Build each manifest's bundle once, when its first case runs."""
        if manifest["name"] not in built:
            output = tmp_path_factory.mktemp("udop-bundle") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=checkpoint,
                        output_path=output,
                        family="udop",
                        task=manifest["task"],
                        precision=manifest["precision"],
                        quantization=manifest.get("quantization"),
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[manifest["name"]] = output
        return built[manifest["name"]]

    return bundle


def _render(path, words):
    from PIL import Image, ImageDraw, ImageFont

    with Image.new("RGB", (512, 224), "white") as image:
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=26)
        x, y = 24, 70
        entries = []
        for word in words:
            box = draw.textbbox((x, y), word, font=font)
            assert 0 <= box[0] < box[2] <= image.width
            assert 0 <= box[1] < box[3] <= image.height
            draw.text((x, y), word, font=font, fill="black")
            entries.append(
                [
                    word,
                    [
                        box[0] * 1000 // image.width,
                        box[1] * 1000 // image.height,
                        box[2] * 1000 // image.width,
                        box[3] * 1000 // image.height,
                    ],
                ]
            )
            x = box[2] + 14
        image.save(path)
    return entries


def _native(bundle, image, prompt, entries, limit):
    command = [
        str(_required_path("TRTMC_BINARY")),
        "run",
        str(bundle),
        "--runtime-root",
        str(_required_path("TRTMC_RUNTIME_ROOT")),
        "--image",
        str(image),
        "--prompt",
        prompt,
        "--set",
        f"ocr_words_json={json.dumps(entries)}",
        "--set",
        f"max_new_tokens={limit}",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert completed.returncode == 0, completed.stderr
    payloads = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, completed.stdout[-2000:]
    return payloads[0]


def _check_sdk(bundle, image, prompt, entries, limit, expected, work):
    import numpy as np
    from PIL import Image

    with Image.open(image) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32) / np.float32(255.0)
    raw = work / "document.rgb.f32"
    np.ascontiguousarray(pixels).tofile(raw)
    results = {}
    for language in ("c", "cpp"):
        consumer = _required_path("TRTMC_NATIVE_BUILD_DIR") / f"test_udop_sdk_{language}"
        assert consumer.is_file(), consumer
        command = [
            str(consumer),
            str(bundle),
            str(_required_path("TRTMC_RUNTIME_ROOT")),
            str(limit),
            str(raw),
            str(pixels.shape[0]),
            str(pixels.shape[1]),
            prompt,
            json.dumps(entries),
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        assert result.returncode == 0, result.stderr
        payloads = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
        assert len(payloads) == 1, result.stdout[-2000:]
        payload = payloads[0]
        assert payload["task"] == "images_text_to_text"
        assert payload["token_ids"] == expected["token_ids"]
        text = bytes.fromhex(payload["text_hex"]).decode("utf-8")
        assert text == expected["text"]
        results[language] = {"token_ids": payload["token_ids"], "text": text}
    record_evidence("sdk", results)


def _reference(checkpoint, image, prompt, entries, limit, native_ids=None):
    from PIL import Image
    import torch
    from transformers import AutoProcessor, LayoutLMv3ImageProcessor, UdopForConditionalGeneration

    assert torch.cuda.is_available()
    old_precision = torch.get_float32_matmul_precision()
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        processor = AutoProcessor.from_pretrained(
            checkpoint, local_files_only=True, apply_ocr=False, use_fast=False
        )
        assert type(processor.image_processor) is LayoutLMv3ImageProcessor
        record_evidence("reference_processor", "LayoutLMv3ImageProcessor (Pillow)")
        model = (
            UdopForConditionalGeneration.from_pretrained(
                checkpoint, local_files_only=True, dtype=torch.float32
            )
            .to("cuda")
            .eval()
        )
        words, boxes = zip(*entries, strict=True)
        with Image.open(image) as source:
            encoding = processor(
                source.convert("RGB"),
                prompt,
                text_pair=list(words),
                boxes=list(boxes),
                return_tensors="pt",
            )
        encoding = encoding.to("cuda")
        with torch.inference_mode():
            sequence = model.generate(
                **encoding, max_new_tokens=limit, do_sample=False, num_beams=1
            )[0].tolist()
            gaps = None
            if native_ids:
                # Teacher forcing on the native tokens; the last one is never fed back.
                decoder = torch.tensor([[0, *native_ids[:-1]]], device="cuda")
                logits = model(**encoding, decoder_input_ids=decoder).logits[0].float()
                chosen = logits.gather(1, torch.tensor(native_ids, device="cuda")[:, None])[:, 0]
                gaps = (logits.max(dim=1).values - chosen).tolist()
        assert sequence[0] == 0
        tokens = sequence[1:]
        return tokens, processor.decode(tokens, skip_special_tokens=True), gaps
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cudnn.allow_tf32 = old_cudnn


def test_official_checkpoint_e2e(case_name, request, tmp_path):
    if case_name is None:
        wanted = _filters(request.config, "--e2e-testcase")
        for item in request.session.items:
            callspec = getattr(item, "callspec", None)
            if callspec is not None and callspec.params.get("case_name") in wanted:
                pytest.skip("this selection belongs to another collected family")
        pytest.fail(f"no collected E2E case matches {sorted(wanted)}", pytrace=False)
    manifest = _OWNER[case_name]
    bundle = request.getfixturevalue("bundles")(manifest)
    checkpoint = request.getfixturevalue("checkpoint")
    case = _CASES[case_name]
    margin = manifest.get("logit_margin")
    prompt = case["prompt"]
    limit = manifest["max_sequence_length"]
    image = tmp_path / "document.png"
    entries = _render(image, case["words"])
    record_evidence(
        "inputs",
        {"image": image, "prompt": prompt, "ocr_words_and_boxes": entries, "max_new_tokens": limit},
    )
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    with evidence_stage("native"):
        native = _native(bundle, image, prompt, entries, limit)
    native_ids, native_text = native["token_ids"], native["text"]
    with evidence_stage("reference"):
        reference_ids, reference_text, gaps = _reference(
            checkpoint, image, prompt, entries, limit, native_ids if margin is not None else None
        )
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence(
        "reference",
        {"reference_text": reference_text, "reference_ids": reference_ids, "logit_gaps": gaps},
    )
    artifacts = {}
    for name, result in (
        ("native", native),
        ("reference", {"text": reference_text, "token_ids": reference_ids}),
    ):
        path = tmp_path / f"{name}-result.json"
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        artifacts[name] = path
    expected_answer = case["expected"]
    visible_answer = native_text.strip() == reference_text.strip() == expected_answer
    token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        a != b for a, b in zip(native_ids, reference_ids, strict=False)
    )
    if margin is None:
        token_check = {
            "name": "token_mismatches",
            "label": "Token mismatches",
            "actual": token_mismatches,
            "operator": "==",
            "expected": 0,
            "passed": token_mismatches == 0,
        }
    else:
        token_check = {
            "name": "greedy_logit_gap",
            "label": "Largest FP32 logit minus the native token's logit",
            "actual": max(gaps),
            "operator": "<=",
            "expected": margin,
            "passed": max(gaps) <= margin,
        }
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy UDOP output",
            "scope": "independent_reference",
            "enforced": True,
            **artifacts,
            "checks": [
                dict(token_check, scope="independent_reference"),
                {
                    "name": "decoded_text",
                    "label": "Decoded text mismatch",
                    "scope": "independent_reference",
                    "actual": int(native_text != reference_text),
                    "operator": "==",
                    "expected": 0,
                    "passed": native_text == reference_text,
                },
                {
                    "name": "visible_answer",
                    "label": "Answer matches the document",
                    "scope": "contract",
                    "actual": visible_answer,
                    "operator": "==",
                    "expected": True,
                    "passed": visible_answer,
                },
            ],
        },
    )
    assert reference_ids and reference_ids[-1] == 1
    if margin is None:
        assert native_ids == reference_ids
    else:
        print(f"largest greedy logit gap {max(gaps):.4g} (margin {margin})")
        assert max(gaps) <= margin, f"greedy logit gap {max(gaps):.4g} > {margin}"
        assert native_ids and native_ids[-1] == 1
    assert native_text == reference_text
    assert visible_answer
    _check_sdk(bundle, image, prompt, entries, limit, native, tmp_path)
