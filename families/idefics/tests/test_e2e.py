# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the exact checkpoint with the independent Transformers implementation."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


FAMILY = "idefics"
TASKS = frozenset({"images_text_to_text"})
TESTS = Path(__file__).resolve().parent
MANIFEST = json.loads((TESTS / "manifests/idefics-80b-instruct.json").read_text("utf-8"))


def _selection(config, name):
    return {
        item.strip()
        for option in (config.getoption(name) or [])
        for item in option.split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    cases = _selection(config, "--e2e-testcase")
    models = _selection(config, "--e2e-model")
    model_list = config.getoption("--e2e-models-file")
    if model_list:
        models.update(
            line.strip()
            for line in Path(model_list).read_text("utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    params = []
    for case in MANIFEST["testcases"]:
        name = case["name"]
        if cases and name not in cases:
            continue
        if models and not models.intersection({FAMILY, MANIFEST["name"], name}):
            continue
        marks = (
            []
            if cases or models
            else [
                pytest.mark.skip(
                    reason="direct E2E requires one of the three explicit E2E selectors"
                )
            ]
        )
        params.append(pytest.param(name, id=name, marks=marks))
    owned = {FAMILY, MANIFEST["name"], *(case["name"] for case in MANIFEST["testcases"])}
    if models.intersection(owned) and not params:
        raise pytest.UsageError("The IDEFICS family was selected but no testcase matched")
    metafunc.parametrize("case_name", params)


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


@pytest.fixture(scope="session")
def bundle(checkpoint, tmp_path_factory):
    from tensorrt_model_connect import BuildRequest, build

    output = tmp_path_factory.mktemp("idefics") / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=output,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return output


def _native(bundle, prompt, image, max_new_tokens):
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    result = subprocess.run(
        [
            str(binary),
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--task",
            MANIFEST["task"],
            "--image",
            str(image),
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(max_new_tokens),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=3600,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return json.loads(result.stdout)


def _check_inputs(checkpoint, image_path, prompt, tmp_path, reference_inputs):
    import numpy as np
    from PIL import Image

    from families.idefics.checkpoint import CheckpointConfig
    from families.idefics.model import _tokenizer_bytes

    root = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(
        ["cmake", "--build", str(root), "--target", "test_idefics_inputs"],
        check=True,
        timeout=300,
    )
    with Image.open(image_path) as opened:
        rgb = opened.convert("RGB")
    raw = tmp_path / "pixels.f32"
    np.asarray(np.asarray(rgb, dtype=np.float32) / 255.0, dtype="<f4").tofile(raw)
    compiled = tmp_path / "native_tokenizer.model"
    raw_config = json.loads((checkpoint / "config.json").read_text("utf-8"))
    compiled.write_bytes(_tokenizer_bytes(checkpoint, CheckpointConfig.from_dict(raw_config)))
    text = (
        "User:<fake_token_around_image><image><fake_token_around_image>"
        f"{prompt.strip(' ')}<end_of_utterance>\nAssistant:"
    )
    native_pixels = tmp_path / "prepared.f32"
    completed = subprocess.run(
        [
            str(root / "test_idefics_inputs"),
            str(compiled),
            text,
            str(raw),
            str(rgb.height),
            str(rgb.width),
            str(native_pixels),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    native_ids = [int(token) for token in completed.stdout.split()]
    reference_ids = reference_inputs["input_ids"][0].tolist()
    assert native_ids == reference_ids
    reference_pixels = reference_inputs["pixel_values"][0, 0].numpy()
    actual_pixels = np.fromfile(native_pixels, dtype="<f4").reshape(reference_pixels.shape)
    np.testing.assert_allclose(actual_pixels, reference_pixels, atol=3e-7, rtol=0)


def _reference_inputs(checkpoint, prompt, image_path):
    from PIL import Image
    from transformers import IdeficsProcessor

    processor = IdeficsProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    text = f"{prompt.strip(' ')}<end_of_utterance>\nAssistant:"
    inputs = processor(text=[["User:", image, text]], return_tensors="pt", add_special_tokens=False)
    return processor, inputs


def _reference(checkpoint, processor, inputs, max_new_tokens):
    import torch
    from transformers import IdeficsForVisionText2Text

    inputs = inputs.to("cuda", dtype=torch.bfloat16)
    model = (
        IdeficsForVisionText2Text.from_pretrained(
            checkpoint, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
        )
        .eval()
        .to("cuda")
    )
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=[2, 32002],
        )
    ids = output[0, inputs["input_ids"].shape[1] :].tolist()
    decoded = processor.tokenizer.decode(ids, skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
    return ids, decoded


@pytest.mark.gpu
def test_e2e(case_name, bundle, checkpoint, tmp_path):
    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    image = TESTS / case["test_image"]
    prompt = case["prompt"]
    count = case["max_new_tokens"]
    record_evidence("inputs", {"image": image, "prompt": prompt, "max_new_tokens": count})
    record_evidence(
        "checkpoint",
        {
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
            "precision": "bf16",
        },
    )
    record_evidence("bundle", {"path": str(bundle), "manifest": MANIFEST})
    record_evidence(
        "thresholds", {"token_ids": "exact equality", "expected_text": case["expected_text"]}
    )
    with evidence_stage("preprocessing"):
        processor, inputs = _reference_inputs(checkpoint, prompt, image)
        _check_inputs(checkpoint, image, prompt, tmp_path, inputs)
    with evidence_stage("native"):
        native = _native(bundle, prompt, image, count)
    record_evidence("native", native)
    with evidence_stage("reference"):
        reference_ids, reference_text = _reference(checkpoint, processor, inputs, count)
    record_evidence("reference", {"reference_ids": reference_ids, "reference_text": reference_text})
    native_ids = native["token_ids"]
    native_text = native["text"]
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert native_text == case["expected_text"]
