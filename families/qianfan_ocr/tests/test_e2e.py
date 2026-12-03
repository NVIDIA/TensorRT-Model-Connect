# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the public native Task with the pinned Transformers Qianfan-OCR model."""

from __future__ import annotations

import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

FAMILY = "qianfan_ocr"
TASKS = frozenset({"images_text_to_text"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((TEST_ROOT / "manifests/qianfan-ocr-bf16.json").read_text())
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _options(config, option: str) -> set[str]:
    return {name.strip() for raw in config.getoption(option) or []
            for name in raw.split(",") if name.strip()}


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _options(config, "--e2e-model")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(line.strip() for line in Path(selection_file).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    cases = _options(config, "--e2e-testcase")
    if not models and not cases:
        selected = [pytest.param(name, marks=pytest.mark.skip(reason="explicit E2E selection required"))
                    for name in CASES]
    else:
        family_selected = bool(models.intersection({FAMILY, MANIFEST["name"]}))
        selected = [name for name in CASES if (not models or family_selected or name in models)
                    and (not cases or name in cases)]
        named_family_case = any(name.startswith("qianfan-ocr-") for name in (models | cases))
        if (family_selected or named_family_case) and not selected:
            raise pytest.UsageError(f"{FAMILY} selection matched no testcase")
    metafunc.parametrize("case_name", selected)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _check_rejects_padded_eos(binary, runtime_root, model_dir, image_path, directory):
    from tensorrt_model_connect.bundle_writer import BundleWriter

    from families.qianfan_ocr.checkpoint import load_config, validate_tokenizer
    from families.qianfan_ocr.model import _runtime_contract

    config = load_config(model_dir)
    payload, tokenizer = validate_tokenizer(model_dir / "tokenizer.json", config)
    padded_id = tokenizer.get_vocab_size()
    assert padded_id < config.text.vocab_size
    contract = _runtime_contract(config, MANIFEST["precision"], MANIFEST["max_sequence_length"])
    contract["eos_token_ids"] = [padded_id]
    invalid = directory / "padded-eos.bundle"
    writer = BundleWriter(invalid)
    writer.set_header(family=FAMILY, task=MANIFEST["task"], backend="trt")
    writer.add_json("runtime.json", contract)
    writer.add_bytes("tokenizer.json", payload)
    writer.finish()
    result = subprocess.run([str(binary), "run", str(invalid), "--runtime-root", str(runtime_root),
                             "--image", str(image_path), "--prompt", "Read the text."],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "stop token is outside the tokenizer vocabulary" in result.stderr


@pytest.fixture(scope="session")
def model_dir() -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
                                  local_files_only=True))


@pytest.fixture(scope="session")
def bundle(model_dir, tmp_path_factory) -> Path:
    target = tmp_path_factory.mktemp(FAMILY) / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=model_dir, output_path=target, family=FAMILY, task=MANIFEST["task"],
            precision=MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        ))
    return target


def _run_json(argv: list[str]) -> dict:
    result = subprocess.run(argv, capture_output=True, text=True, timeout=1800)
    if result.returncode:
        raise AssertionError(f"{argv[0]} exited {result.returncode}\n{result.stderr[-4000:]}")
    for line in reversed(result.stdout.splitlines()):
        try:
            payload = json.loads(line)
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload
    raise AssertionError(f"command produced no JSON: {argv[0]}\n{result.stdout[-2000:]}")


@lru_cache(maxsize=1)
def _processor(model_dir: Path):
    from transformers import QianfanOCRProcessor

    return QianfanOCRProcessor.from_pretrained(model_dir, local_files_only=True)


def _reference_inputs(processor, image, prompt: str):
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt},
    ]}]
    return processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt")


def _compare_preprocessing(probe: Path, model_dir: Path, image, prompt: str, reference, directory: Path):
    import numpy as np

    rgb, text, patch_file = (directory / name for name in ("pixels.rgb", "prompt.txt", "patches.f32"))
    rgb.write_bytes(image.tobytes())
    text.write_text(prompt, encoding="utf-8")
    native = _run_json([str(probe), "prepare", str(model_dir / "tokenizer.json"), str(rgb),
                        str(image.height), str(image.width), str(text), str(patch_file)])
    assert native["ids"] == reference["input_ids"][0].tolist()
    tiles = reference["pixel_values"].numpy()
    count, channels, height, width = tiles.shape
    assert native["tiles"] == count
    patch_size = 14
    patches = tiles.reshape(count, channels, height // patch_size, patch_size,
                            width // patch_size, patch_size).transpose(0, 2, 4, 1, 3, 5)
    expected = patches.reshape(count, (height // patch_size) * (width // patch_size), -1)
    actual = np.fromfile(patch_file, dtype=np.float32).reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=4e-7, rtol=0)


def _compare_tokenizer(probe: Path, model_dir: Path, directory: Path) -> None:
    from tokenizers import Tokenizer

    tokenizer_path = model_dir / "tokenizer.json"
    texts = ["Café / Cafe\u0301", "他是<IMG_CONTEXT>사람🙂", "He'S 'ſ WE'VE 012345",
             "A\vB\u0085C\u00a0\r\n", "数字1２Ⅳ𐄇", "<quad>你<|im_end|>"]
    data = directory / "tokenizer-texts.json"
    data.write_text(json.dumps(texts), encoding="utf-8")
    command = [str(probe), "tokenize", str(tokenizer_path), str(data)]
    actual = json.loads(subprocess.check_output(command, text=True, timeout=30))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    ids = [tokenizer.encode(text).ids for text in texts]
    expected = [{"ids": tokens, "text": tokenizer.decode(tokens)} for tokens in ids]
    assert actual == expected

    invalid = directory / "malformed-utf8.txt"
    invalid.write_bytes(b"\xff")
    result = subprocess.run([str(probe), "tokenize-invalid", str(tokenizer_path), str(invalid)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and "not valid UTF-8" in result.stderr


@lru_cache(maxsize=1)
def _reference_model(model_dir: Path):
    import torch
    from transformers import QianfanOCRForConditionalGeneration

    # Eager FP32 supplies an independent oracle and avoids backend-dependent BF16 rounding.
    model, info = QianfanOCRForConditionalGeneration.from_pretrained(
        model_dir, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["unexpected_keys"] and not info["mismatched_keys"], info
    return model.to("cuda").eval()


@pytest.fixture
def fp32_reference_math():
    import torch

    matmul = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(matmul)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def test_e2e(case_name: str, model_dir: Path, bundle: Path, tmp_path: Path, fp32_reference_math):
    import numpy as np
    import torch
    from PIL import Image

    case = CASES[case_name]
    image_path = TEST_ROOT / case["image"]
    processor = _processor(model_dir)
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    build_root = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    probe = _required_path(str(build_root / f"test_{FAMILY}_runtime"), f"test_{FAMILY}_runtime")
    record_evidence("checkpoint", {name: MANIFEST[name] for name in ("hf_id", "hf_revision", "precision")})
    record_evidence("inputs", {"image": image_path, "prompt": case["prompt"],
                               "visible_text": case["visible_text"]})
    record_evidence("reproduction", {"command": ["trtmc", "run", MANIFEST["bundle"], "--image",
                                                 case["image"], "--prompt", case["prompt"],
                                                 "--max-new-tokens", str(case["max_new_tokens"])]})

    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    inputs = _reference_inputs(processor, image, case["prompt"])
    with evidence_stage("preprocess"):
        _compare_preprocessing(probe, model_dir, image, case["prompt"], inputs, tmp_path)
        _compare_tokenizer(probe, model_dir, tmp_path)

    with evidence_stage("native"):
        _check_rejects_padded_eos(binary, runtime_root, model_dir, image_path, tmp_path)
        native = _run_json([str(binary), "run", str(bundle), "--runtime-root", str(runtime_root),
                            "--image", str(image_path), "--prompt", case["prompt"],
                            "--max-new-tokens", str(case["max_new_tokens"])])
    record_evidence("native", {"text": native["text"], "token_ids": native["token_ids"]})

    with evidence_stage("reference"):
        model = _reference_model(model_dir)
        inputs = inputs.to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, use_cache=True,
                                    max_new_tokens=case["max_new_tokens"])
        reference_ids = output[0, inputs["input_ids"].shape[-1]:].tolist()
        reference_text = processor.decode(reference_ids, skip_special_tokens=True)
    description = "Transformers QianfanOCRForConditionalGeneration FP32 eager greedy generation"
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids,
                                  "source": description})

    native_ids, native_text = native["token_ids"], native["text"]
    native_file = tmp_path / "native_ids.npy"
    reference_file = tmp_path / "reference_ids.npy"
    np.save(native_file, np.asarray(native_ids, dtype=np.int64))
    np.save(reference_file, np.asarray(reference_ids, dtype=np.int64))
    token_mismatches = abs(len(native_ids) - len(reference_ids)) + sum(
        left != right for left, right in zip(native_ids, reference_ids, strict=False))
    record_evidence("reference_comparison", {
        "label": description,
        "scope": "independent_reference",
        "enforced": True,
        "native": native_file,
        "reference": reference_file,
        "checks": [
            {"name": "token_mismatches", "label": "Greedy token mismatches",
             "scope": "independent_reference", "actual": token_mismatches,
             "expected": 0, "operator": "==", "passed": token_mismatches == 0},
        ],
    })
    stop_ids = model.generation_config.eos_token_id
    stop_ids = {stop_ids} if type(stop_ids) is int else set(stop_ids)

    def normalized(text: str) -> str:
        return " ".join(text.casefold().split())

    with evidence_stage("compare"):
        assert native_ids == reference_ids
        assert native_text == reference_text
        assert normalized(native_text) == normalized(case["visible_text"])
        assert 0 < len(reference_ids) <= case["max_new_tokens"]
        assert len(reference_ids) == case["max_new_tokens"] or reference_ids[-1] in stop_ids
