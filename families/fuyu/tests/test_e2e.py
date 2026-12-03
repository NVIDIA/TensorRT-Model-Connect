# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native ImagesTextToText Task versus the original Transformers Fuyu model."""

import json
import os
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageDraw, ImageFont
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "fuyu"
MANIFEST = json.loads((Path(__file__).parent / "manifests/fuyu-8b-bf16.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _selection(config, flag):
    return {name.strip() for value in config.getoption(flag) for name in value.split(",") if name.strip()}


def _models(config):
    models = _selection(config, "--e2e-model")
    if selection_file := config.getoption("--e2e-models-file"):
        models.update(line.strip() for line in Path(selection_file).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    return models


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _models(config)
    cases = _selection(config, "--e2e-testcase")
    family_selected = bool(models & {FAMILY, MANIFEST["name"]})
    selected = [name for name in CASES if (not models or family_selected or name in models)
                and (not cases or name in cases)]
    named_case = any(name.startswith("fuyu-8b-") for name in models | cases)
    if (family_selected or named_case) and not selected:
        raise pytest.UsageError("Fuyu selection matched no testcase")
    if not models and not cases:
        selected = [pytest.param(None, marks=pytest.mark.skip(reason="Select a Fuyu E2E case"))]
    elif cases and not models and not selected:
        selected = [None]
    metafunc.parametrize("case_name", selected)


def _check_case_selection(case_name, request):
    cases = _selection(request.config, "--e2e-testcase")
    if cases and not _models(request.config):
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        }
        if unmatched := cases - collected:
            pytest.fail(f"Fuyu E2E selection matched no testcase: {sorted(unmatched)}")
    if case_name is None:
        pytest.skip("The selection belongs to another collected family")


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


@pytest.fixture(scope="session")
def bundle(checkpoint, tmp_path_factory):
    output = tmp_path_factory.mktemp("fuyu-bundle") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir=checkpoint, output_path=output, family=MANIFEST["family"],
                           task=MANIFEST["task"], precision=MANIFEST["precision"],
                           max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    return output


def _reference(checkpoint, path, case):
    import torch
    from transformers import FuyuConfig, FuyuForCausalLM, FuyuProcessor

    assert case["reference_backend"] == "hf_transformers"
    assert case["reference_precision"] == "fp32"
    processor = FuyuProcessor.from_pretrained(checkpoint, local_files_only=True)

    # The old checkpoint declares theta at the root. Transformers 5.2 creates
    # the nested Persimmon config with a generic theta of 10000 when the legacy
    # value is absent there. Keep the original Persimmon config from the Hub.
    config = FuyuConfig.from_pretrained(checkpoint, local_files_only=True)
    raw = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    config.text_config.rope_parameters["rope_theta"] = raw["rope_theta"]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    model = None
    try:
        model, info = FuyuForCausalLM.from_pretrained(
            checkpoint, config=config, local_files_only=True, dtype=torch.float32,
            attn_implementation="eager", output_loading_info=True,
        )
        assert not any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys")), info
        model = model.eval().to("cuda")
        with Image.open(path) as image:
            inputs = processor(images=image.convert("RGB"), text=case["prompt"], return_tensors="pt")
        inputs.pop("mm_token_type_ids", None)
        inputs = inputs.to("cuda")
        with torch.inference_mode():
            generated = model.generate(
                **inputs, max_new_tokens=case["max_new_tokens"], do_sample=False,
            )
        token_ids = generated[0, inputs.input_ids.shape[1]:].cpu().tolist()
        return {
            "reference_ids": token_ids,
            "reference_text": processor.tokenizer.decode(token_ids, skip_special_tokens=True),
        }
    finally:
        del model
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision(previous)


def _required_path(name):
    setting = os.environ.get(name)
    assert setting and Path(setting).exists(), f"Fuyu E2E requires {name}"
    return Path(setting)


def _image(path):
    image = Image.new("RGB", (480, 360), "white")
    draw = ImageDraw.Draw(image)
    shape = [(175, 40), (305, 40), (385, 120), (385, 240),
             (305, 320), (175, 320), (95, 240), (95, 120)]
    draw.polygon(shape, fill=(202, 26, 32))
    draw.text((240, 180), "STOP", fill="white", anchor="mm", font=ImageFont.load_default(size=94))
    image.save(path)


@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name, request, tmp_path):
    _check_case_selection(case_name, request)
    case = CASES[case_name]
    checkpoint = request.getfixturevalue("checkpoint")
    bundle = request.getfixturevalue("bundle")
    assert case["oracle"] == "greedy_tokens"
    path = tmp_path / "stop-sign.png"
    _image(path)
    record_evidence("inputs", {"image": path, "prompt": case["prompt"]})

    binary, runtime = _required_path("TRTMC_BINARY"), _required_path("TRTMC_RUNTIME_ROOT")
    with evidence_stage("native"):
        completed = subprocess.run(
            [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
             "--image", str(path), "--prompt", case["prompt"],
             "--max-new-tokens", str(case["max_new_tokens"])],
            capture_output=True, text=True, timeout=1800,
        )
        assert completed.returncode == 0, completed.stderr
        native = json.loads(completed.stdout)
    record_evidence("native", native)
    with evidence_stage("reference"):
        reference = _reference(checkpoint, path, case)
    record_evidence("reference", reference)

    native_ids, reference_ids = native["token_ids"], reference["reference_ids"]
    native_text, reference_text = native["text"], reference["reference_text"]
    expected_word = case["expected_word"]
    mismatches = sum(actual != expected for actual, expected in zip(native_ids, reference_ids))
    mismatches += abs(len(native_ids) - len(reference_ids))
    semantic_failures = sum(
        not _answer_matches(expected_word, answer) for answer in (native_text, reference_text)
    )
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(json.dumps(reference, ensure_ascii=False), encoding="utf-8")
    record_evidence("reference_comparison", {
        "label": case_name,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_path,
        "reference": reference_path,
        "checks": [
            _exact_check("token_mismatches", "Greedy token mismatches", mismatches),
            _exact_check("text_mismatches", "Decoded text mismatches", int(native_text != reference_text)),
            _exact_check("semantic_failures", f"Answers inconsistent with the {expected_word} fixture", semantic_failures),
        ],
    })
    assert 0 < len(native_ids) <= case["max_new_tokens"]
    assert native_ids == reference_ids
    assert native_text == reference_text
    for answer in (native_text, reference_text):
        _assert_semantic_answer(expected_word, answer)


def _exact_check(name, label, count):
    return {
        "name": name, "label": label, "scope": "independent_reference",
        "actual": count, "operator": "==", "expected": 0, "passed": count == 0,
    }


def _answer_matches(expected_word, answer):
    allowed = {
        "stop": {'stop', 'stop.', 'the word "stop" is written on the sign.'},
        "red": {'red', 'red.', 'the sign is red.', 'it is red.'},
    }
    normalized = " ".join(answer.casefold().split())
    return normalized in allowed[expected_word]


def _assert_semantic_answer(expected_word, answer):
    assert _answer_matches(expected_word, answer), f"Unexpected Fuyu answer: {answer!r}"
