# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""End-to-end validation of Llama 4 against Hugging Face Transformers."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


FAMILY = "llama4"
TESTS = Path(__file__).resolve().parent
MANIFEST = json.loads(
    (TESTS / "manifests/llama-4-scout-17b-16e-instruct-bf16.json").read_text("utf-8")
)


def _selection(config, name: str) -> set[str]:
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
            else [pytest.mark.skip(reason="direct E2E requires one of the explicit E2E selectors")]
        )
        params.append(pytest.param(name, id=name, marks=marks))
    owned = {FAMILY, MANIFEST["name"], *(case["name"] for case in MANIFEST["testcases"])}
    if models.intersection(owned) and not params:
        raise pytest.UsageError("The llama4 family was selected but no testcase matched")
    metafunc.parametrize("case_name", params)


def _normalize_short_answer(text: str) -> str:
    return " ".join(text.strip().lower().split())


@pytest.fixture(scope="session")
def checkpoint() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="session")
def bundle(checkpoint: Path, tmp_path_factory) -> Path:
    from tensorrt_model_connect import BuildRequest, build

    output = tmp_path_factory.mktemp("llama4") / MANIFEST["bundle"]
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


def _run_native_cli(bundle: Path, prompt: str, image: Path, max_new_tokens: int) -> dict:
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


def _run_sdk_consumer(
    target: str,
    bundle: Path,
    rgb_f32: Path,
    height: int,
    width: int,
    prompt: str,
    max_new_tokens: int,
) -> dict:
    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    exe = build_dir / target
    if not exe.is_file():
        subprocess.run(["cmake", "--build", str(build_dir), "--target", target], check=True)
    result = subprocess.run(
        [
            str(exe),
            str(bundle),
            str(runtime),
            str(rgb_f32),
            str(height),
            str(width),
            prompt,
            str(max_new_tokens),
        ],
        text=True,
        capture_output=True,
        check=False,
        timeout=3600,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    return json.loads(result.stdout)


def _reference_inputs(checkpoint: Path, prompt: str, image_path: Path):
    from PIL import Image
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    return processor, image, inputs


def _check_host_inputs(
    checkpoint: Path,
    image,
    prompt: str,
    tmp_path: Path,
    reference_inputs,
) -> tuple[Path, int, int]:
    import numpy as np
    import torch

    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    exe = build_dir / "test_llama4_host"
    if not exe.is_file():
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "test_llama4_host"],
            check=True,
        )
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    rgb_path = tmp_path / "input_rgb.f32"
    np.ascontiguousarray(rgb, dtype="<f4").tofile(rgb_path)
    completed = subprocess.run(
        [
            str(exe),
            "--preprocess",
            str(rgb_path),
            str(image.height),
            str(image.width),
            "336",
            "16",
        ],
        capture_output=True,
        check=True,
        timeout=120,
    )
    _, _, num_tiles_s = completed.stderr.decode("utf-8").strip().split()
    ref_pv = reference_inputs["pixel_values"]
    assert int(num_tiles_s) == ref_pv.shape[0]
    actual_u16 = np.frombuffer(completed.stdout, dtype="<u2").reshape(tuple(ref_pv.shape))
    expected_u16 = ref_pv.to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    assert np.array_equal(actual_u16, expected_u16)

    # Verify structured native prompt token IDs match Llama4Processor exactly.
    prompt_out = subprocess.run(
        [
            str(exe),
            "--prompt",
            str(checkpoint / "tokenizer.json"),
            "202048",
            str(rgb_path),
            str(image.height),
            str(image.width),
            "336",
            "16",
            "144",
        ],
        input=prompt,
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    native_prompt_ids = [int(x) for x in prompt_out.stdout.strip().split()]
    ref_prompt_ids = reference_inputs["input_ids"][0].tolist()
    assert native_prompt_ids == ref_prompt_ids
    return rgb_path, image.height, image.width


def _run_reference(
    checkpoint: Path, processor, inputs, max_new_tokens: int
) -> tuple[list[int], str]:
    import torch
    from transformers import Llama4ForConditionalGeneration
    from transformers.models.llama4.modeling_llama4 import Llama4VisionRotaryEmbedding

    model = (
        Llama4ForConditionalGeneration.from_pretrained(
            checkpoint,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .to("cuda")
    )
    if model.vision_model.rotary_embedding.freqs_ci.is_meta:
        model.vision_model.rotary_embedding = Llama4VisionRotaryEmbedding(
            model.config.vision_config
        )
    gpu_inputs = {
        k: v.to("cuda", dtype=torch.bfloat16) if v.is_floating_point() else v.to("cuda")
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        output = model.generate(
            **gpu_inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
        )
    gen_ids = output[0, inputs["input_ids"].shape[1] :].tolist()
    decoded = processor.tokenizer.decode(gen_ids, skip_special_tokens=True)
    del model, gpu_inputs
    torch.cuda.empty_cache()
    return gen_ids, decoded


@pytest.mark.gpu
def test_e2e(case_name: str, bundle: Path, checkpoint: Path, tmp_path: Path):
    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    image_path = TESTS / case["test_image"]
    prompt = case["prompt"]
    max_new = case["max_new_tokens"]

    record_evidence("inputs", {"image": image_path, "prompt": prompt, "max_new_tokens": max_new})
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
        "thresholds",
        {"token_ids": "exact equality", "expected_answer": case["expected_answer"]},
    )

    with evidence_stage("preprocessing"):
        processor, pil_image, ref_inputs = _reference_inputs(checkpoint, prompt, image_path)
        rgb_path, height, width = _check_host_inputs(
            checkpoint, pil_image, prompt, tmp_path, ref_inputs
        )

    with evidence_stage("native"):
        native = _run_native_cli(bundle, prompt, image_path, max_new)
        sdk_c = _run_sdk_consumer(
            "test_llama4_sdk_c", bundle, rgb_path, height, width, prompt, max_new
        )
        sdk_cpp = _run_sdk_consumer(
            "test_llama4_sdk_cpp", bundle, rgb_path, height, width, prompt, max_new
        )
    assert sdk_c == {"text": native["text"], "token_ids": native["token_ids"]}
    assert sdk_cpp == {"text": native["text"], "token_ids": native["token_ids"]}
    record_evidence("native", native)

    with evidence_stage("reference"):
        reference_ids, reference_text = _run_reference(checkpoint, processor, ref_inputs, max_new)
    record_evidence("reference", {"reference_ids": reference_ids, "reference_text": reference_text})

    native_ids = native["token_ids"]
    native_text = native["text"]
    eos_ids = {200001, 200007, 200008}
    native_prefix_ids = []
    for tid in native_ids:
        if tid in eos_ids:
            break
        native_prefix_ids.append(tid)
    ref_prefix_ids = []
    for tid in reference_ids:
        if tid in eos_ids:
            break
        ref_prefix_ids.append(tid)
    native_before_stop = processor.tokenizer.decode(native_prefix_ids, skip_special_tokens=True)
    ref_before_stop = processor.tokenizer.decode(ref_prefix_ids, skip_special_tokens=True)
    expected_norm = _normalize_short_answer(case["expected_answer"])

    native_json_path = tmp_path / "native_output.json"
    ref_json_path = tmp_path / "reference_output.json"
    native_json_path.write_text(json.dumps({"text": native_text, "token_ids": native_ids}), "utf-8")
    ref_json_path.write_text(
        json.dumps({"text": reference_text, "token_ids": reference_ids}), "utf-8"
    )
    token_mismatches = int(native_ids != reference_ids)
    text_mismatches = int(native_text != reference_text)
    answer_mismatches = int(
        _normalize_short_answer(native_before_stop) != expected_norm
        or _normalize_short_answer(ref_before_stop) != expected_norm
    )
    record_evidence(
        "reference_comparison",
        {
            "label": case_name,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_json_path,
            "reference": ref_json_path,
            "checks": [
                {
                    "name": "token_id_mismatches",
                    "label": "Generated token ID mismatches",
                    "scope": "independent_reference",
                    "actual": token_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": token_mismatches == 0,
                },
                {
                    "name": "text_mismatches",
                    "label": "Decoded text mismatches",
                    "scope": "independent_reference",
                    "actual": text_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": text_mismatches == 0,
                },
                {
                    "name": "answer_mismatches",
                    "label": "Expected answer mismatches",
                    "scope": "independent_reference",
                    "actual": answer_mismatches,
                    "operator": "==",
                    "expected": 0,
                    "passed": answer_mismatches == 0,
                },
            ],
        },
    )

    assert native_ids == reference_ids
    assert native_text == reference_text
    assert _normalize_short_answer(native_before_stop) == expected_norm
    assert _normalize_short_answer(ref_before_stop) == expected_norm
