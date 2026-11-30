# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent offline Transformers comparison for the native LLaVA-NeXT task."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from .reference_inputs import check_inputs

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifests/llava-next-mistral-7b.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
FAMILY = MANIFEST["family"]


def _name_set(values):
    return {name.strip() for value in values or () for name in value.split(",") if name.strip()}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _name_set(config.getoption("--e2e-model"))
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models |= {
            line.strip()
            for line in Path(model_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    requested = _name_set(config.getoption("--e2e-testcase"))
    family_selected = bool(models & {FAMILY, MANIFEST["name"]})
    selected = [
        name
        for name in CASES
        if (not models or family_selected or name in models)
        and (not requested or name in requested)
    ]
    if (family_selected or models & CASES.keys()) and not selected:
        raise pytest.UsageError("The selected LLaVA-NeXT model and testcase filters do not overlap")
    if models or requested:
        metafunc.parametrize("case_name", selected or [None])
    else:
        metafunc.parametrize(
            "case_name",
            [
                pytest.param(
                    name, marks=pytest.mark.skip(reason="Select a model or testcase for E2E")
                )
                for name in CASES
            ],
        )


@pytest.fixture(scope="session")
def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="session")
def bundle(checkpoint, tmp_path_factory):
    import torch

    assert torch.cuda.is_available(), "LLaVA-NeXT E2E requires CUDA"
    path = tmp_path_factory.mktemp(FAMILY) / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=path,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    return path


def _required_path(env_name):
    raw = os.environ.get(env_name)
    assert raw and Path(raw).exists(), f"LLaVA-NeXT E2E requires {env_name}"
    return Path(raw).absolute()


@pytest.fixture(scope="session")
def input_probe():
    directory = _required_path("TRTMC_NATIVE_BUILD_DIR")
    name = "test_llava_next_input_probe"
    subprocess.run(
        ["cmake", "--build", str(directory), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return directory / name


def _reference(directory, image_file, question, length):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaNextForConditionalGeneration

    processor = AutoProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    with Image.open(image_file) as image:
        inputs = processor(images=image.convert("RGB"), text=prompt, return_tensors="pt")
    inputs = inputs.to("cuda", dtype=torch.float16)
    model = (
        LlavaNextForConditionalGeneration.from_pretrained(
            directory,
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    try:
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=length, do_sample=False)
        ids = output[0, inputs.input_ids.shape[1] :].tolist()
        return ids, processor.decode(ids, skip_special_tokens=True)
    finally:
        del model, inputs
        torch.cuda.empty_cache()


def _native(bundle_path, image_file, case):
    binary = _required_path("TRTMC_BINARY")
    root = _required_path("TRTMC_RUNTIME_ROOT")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(root), env.get("LD_LIBRARY_PATH"))))
    result = subprocess.run(
        [
            str(binary),
            "run",
            str(bundle_path),
            "--runtime-root",
            str(root),
            "--task",
            MANIFEST["task"],
            "--image",
            str(image_file),
            "--prompt",
            case["prompt"],
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    payloads = [
        json.loads(line)
        for line in result.stdout.splitlines()
        if line.startswith("{") and line.endswith("}")
    ]
    assert len(payloads) == 1, result.stdout
    return payloads[0]


def test_checkpoint_e2e(case_name, request, tmp_path):
    if case_name is None:
        selected = _name_set(request.config.getoption("--e2e-testcase"))
        known = {
            other.callspec.params["case_name"]
            for other in request.session.items
            if hasattr(other, "callspec") and "case_name" in other.callspec.params
        }
        if selected and not selected & known:
            pytest.fail(f"No collected E2E case matches {sorted(selected)}")
        pytest.skip("Selected testcase belongs to another model")
    directory = request.getfixturevalue("checkpoint")
    case = CASES[case_name]
    image_file = ROOT / case["test_image"]
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}
    )
    record_evidence("inputs", {"image": image_file, "prompt": case["prompt"]})

    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    with Image.open(image_file) as image:
        preprocessing = check_inputs(
            processor,
            image.convert("RGB"),
            directory,
            request.getfixturevalue("input_probe"),
            tmp_path,
            case["prompt"],
        )
    record_evidence("preprocessing", preprocessing)
    bundle_path = request.getfixturevalue("bundle")
    reference_ids, reference_text = _reference(
        directory, image_file, case["prompt"], case["max_new_tokens"]
    )
    actual = _native(bundle_path, image_file, case)
    native_ids, native_text = actual["token_ids"], actual["text"]
    record_evidence("native", {"token_ids": native_ids, "text": native_text})
    record_evidence("reference", {"reference_ids": reference_ids, "reference_text": reference_text})
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    for path, ids, text in (
        (native_path, native_ids, native_text),
        (reference_path, reference_ids, reference_text),
    ):
        path.write_text(json.dumps({"token_ids": ids, "text": text}, ensure_ascii=False))
    mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        a != b for a, b in zip(native_ids, reference_ids)
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy Transformers generation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": [
                {
                    "name": name,
                    "label": label,
                    "scope": "independent_reference",
                    "actual": errors,
                    "operator": "==",
                    "expected": 0,
                    "passed": errors == 0,
                }
                for name, label, errors in (
                    ("token_mismatches", "Generated token mismatches", mismatches),
                    ("text_mismatch", "Decoded text mismatch", int(native_text != reference_text)),
                )
            ],
        },
    )
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert _normalized_answer(native_text) == _normalized_answer(case["expected_answer"])
    assert _normalized_answer(reference_text) == _normalized_answer(case["expected_answer"])


def _normalized_answer(text):
    return " ".join(text.strip().rstrip(".").casefold().split())
