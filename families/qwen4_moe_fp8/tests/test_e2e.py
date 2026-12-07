# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise real text and image requests against the official checkpoint's reference."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

from .inputs import make_image, pixel_digest


_ROOT = Path(__file__).parent
_MANIFEST = json.loads((_ROOT / "manifests/qwen4-35b-a3b-fp8.json").read_text(encoding="utf-8"))
_NAME = _MANIFEST["name"]
_FAMILY = _MANIFEST["family"]
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _option_values(config, name):
    return {
        value.strip()
        for item in config.getoption(name, default=[]) or []
        for value in item.split(",")
        if value.strip()
    }


def _selected(request, case):
    models = _option_values(request.config, "--e2e-model")
    if selection := request.config.getoption("--e2e-models-file", default=None):
        models.update(
            value
            for line in Path(selection).read_text(encoding="utf-8").splitlines()
            if (value := line.strip()) and not value.startswith("#")
        )
    cases = _option_values(request.config, "--e2e-testcase")
    own_names = set(_CASES)
    if models & {_FAMILY, _NAME}:
        matching_models = own_names
    else:
        matching_models = own_names & models if models else own_names
    if cases:
        collected = {
            str(item.callspec.params["case_name"])
            for item in request.session.items
            if hasattr(item, "callspec")
            and "case_name" in item.callspec.params
            and item.name.startswith("test_e2e[")
        }
        if (models and matching_models and not cases & matching_models) or (
            not models and not cases & collected
        ):
            pytest.fail(f"No Qwen4 FP8 E2E testcase matches {sorted(cases)}")
        matching_models &= cases
    if case["name"] not in matching_models:
        return False
    return bool(models or cases or os.environ.get("TRTMC_E2E") == "1")


@pytest.fixture(scope="session")
def _build(tmp_path_factory):
    from huggingface_hub import constants, snapshot_download
    from tensorrt_model_connect.build import BuildRequest, build

    checkpoint = Path(
        snapshot_download(
            repo_id=_MANIFEST["hf_id"],
            revision=_MANIFEST["hf_revision"],
            local_files_only=constants.HF_HUB_OFFLINE,
        )
    )
    bundle = tmp_path_factory.mktemp("qwen4-fp8-bundle") / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=_FAMILY,
            task=_MANIFEST["task"],
            precision=_MANIFEST["precision"],
            quantization=_MANIFEST["quantization"],
            max_sequence_length=_MANIFEST["max_sequence_length"],
            tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
        )
    )
    return bundle


def _native(bundle, case, image):
    binary = Path(os.environ["TRTMC_BINARY"])
    root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    command = [
        str(binary.resolve()),
        "run",
        str(bundle),
        "--runtime-root",
        str(root),
        "--prompt",
        case["prompt"],
        "--max-new-tokens",
        str(case["max_new_tokens"]),
        "--temperature",
        "0.0",
        "--top-k",
        "1",
        "--top-p",
        "1.0",
        "--use-chat-template",
        "true",
        "--enable-thinking",
        "false",
    ]
    if image is not None:
        command.extend(("--image", str(image)))
    completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=3600)
    assert completed.returncode == 0, completed.stderr[-4000:]
    for line in reversed(completed.stdout.splitlines()):
        if line.lstrip().startswith("{"):
            return json.loads(line)
    pytest.fail("TensorRT Model Connect CLI produced no generation response")


def _assert_generation(actual, expected, case):
    native_ids, reference_ids = actual["token_ids"], expected["reference_ids"]
    assert 0 < len(reference_ids) <= case["max_new_tokens"]
    assert 0 < len(native_ids) <= case["max_new_tokens"]
    if "image" not in case:
        assert native_ids == reference_ids
    native_text = actual["text"].strip().casefold()
    reference_text = expected["reference_text"].strip().casefold()
    assert native_text == reference_text
    assert reference_text == case["expected"].casefold()


@pytest.mark.parametrize("case_name", tuple(_CASES))
def test_e2e(case_name, request, tmp_path):
    case = _CASES[case_name]
    if not _selected(request, case):
        pytest.skip("Select the Qwen4 FP8 checkpoint E2E")
    image = make_image(tmp_path, case)
    inputs = {"prompt": case["prompt"]}
    if image is not None:
        inputs["image"] = image
    record_evidence("inputs", inputs)
    with evidence_stage("build"):
        bundle = request.getfixturevalue("_build")
    with evidence_stage("native"):
        actual = _native(bundle, case, image)
        record_evidence("native", actual)
    mark_loaded()
    with evidence_stage("reference"):
        reference = json.loads((_ROOT / "reference.json").read_text(encoding="utf-8"))
        assert reference["transformers"] == "5.26.0"
        assert reference["hf_revision"] == _MANIFEST["hf_revision"]
        expected = reference["cases"][case["name"]]
        assert (
            expected["prompt"],
            expected["max_new_tokens"],
            expected["image_pixels_crc32"],
        ) == (case["prompt"], case["max_new_tokens"], pixel_digest(image))
        record_evidence("reference", expected)
    _assert_generation(actual, expected, case)
