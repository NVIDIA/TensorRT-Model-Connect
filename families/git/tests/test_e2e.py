# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned GIT checkpoint -> TensorRT bundle -> native Task -> exact image captions."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/git-base.json").read_text())


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_filters = set()
    for value in metafunc.config.getoption("--e2e-model"):
        model_filters.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(Path(models_file).read_text().splitlines())
    case_filters = set()
    for value in metafunc.config.getoption("--e2e-testcase"):
        case_filters.update(value.split(","))
    enabled = bool(model_filters or case_filters)
    parameters = []
    for case in MANIFEST["testcases"]:
        if model_filters and not model_filters.intersection({"git", MANIFEST["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select GIT E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_GIT_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _images():
    import numpy as np
    from PIL import Image, ImageDraw

    sign = Image.new("RGB", (320, 240), "white")
    draw = ImageDraw.Draw(sign)
    draw.rectangle((40, 30, 280, 210), fill="red")
    draw.text((130, 110), "STOP", fill="white")
    tree = Image.new("RGB", (241, 319), "skyblue")
    draw = ImageDraw.Draw(tree)
    draw.rectangle((0, 220, 241, 319), fill="green")
    draw.rectangle((100, 120, 130, 250), fill="brown")
    draw.ellipse((35, 40, 200, 180), fill="darkgreen")
    return np.asarray(sign), np.asarray(tree)


def _check_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    texts = ["", "an image of", "A CAFÉ e\u0301 picture.", "中文 captions 123!", "[CLS]A[MASK] "]
    texts.extend(["cat\U0002B820", "cat\U0002B920", "1\u20e3", "Việt", "Vie\u0323\u0302t", "ẞ"])
    ids = [tokenizer.encode("a word, isn't it?"), tokenizer.encode("unaffable trees."),
           [tokenizer.convert_tokens_to_ids("##ing"), tokenizer.convert_tokens_to_ids("a"),
            tokenizer.convert_tokens_to_ids("tree"), tokenizer.sep_token_id]]
    requests = tmp_path / "tokenizer.json"
    requests.write_text(json.dumps({"texts": texts, "ids": ids}, ensure_ascii=False))
    command = [str(native_build / "git_tokenizer"), str(model_dir / "tokenizer.json"), str(requests)]
    output = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(output.stdout) == {"encoded": [tokenizer.encode(text) for text in texts],
        "decoded": [tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False) for tokens in ids]}


def _reference(model_dir, requests, limit):
    import torch
    from transformers import AutoProcessor, GitForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False, use_fast=False)
    model = GitForCausalLM.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=False,
                                         attn_implementation="eager").cuda().eval()
    expected = []
    for image, prompt in requests:
        source = processor.tokenizer.encode(prompt)[:-1]
        inputs = processor(images=image, return_tensors="pt").to("cuda")
        ids = torch.tensor([source], device="cuda")
        # Full-prefix eager evaluation is independent of the native KV implementation.
        with torch.inference_mode():
            output = model.generate(pixel_values=inputs.pixel_values, input_ids=ids,
                attention_mask=torch.ones_like(ids), use_cache=False, do_sample=False, num_beams=1,
                max_new_tokens=limit, eos_token_id=model.config.eos_token_id, pad_token_id=model.config.pad_token_id)
        tokens = output[0, len(source):].tolist()
        expected.append({"source_ids": source, "token_ids": tokens,
            "text": processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            "pixel_values": inputs.pixel_values.cpu().numpy()})
    return expected


def _native_helpers(native_build):
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        command = ["cmake", "--build", str(native_build), "--target", "test_git_task_contract"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": command})
            subprocess.run(command, check=True, timeout=1800)
    for name in ("git_tokenizer", "test_git_sdk_cpp", "test_git_task_contract"):
        helper = native_build / name
        assert helper.is_file() and os.access(helper, os.X_OK), f"missing native executable: {helper}"


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    import numpy as np
    from families.git.tests.math_check import check_math

    assert case["reference_precision"] == "fp32"
    check_math()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "git"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime)).resolve()
    _native_helpers(native_build)
    _check_tokenizer(model_dir, native_build, tmp_path)
    first, second = _images()
    from PIL import Image
    fixture = ROOT / case["test_image"]
    with Image.open(fixture) as saved:
        np.testing.assert_array_equal(np.asarray(saved.convert("RGB")), first)
    inputs = [(first, ""), (second, ""), (first, case["test_prompt"]), (first, "")]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_GIT_MODEL_DIR"):
        checkpoint.update(source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"])
    record_evidence("checkpoint", checkpoint)
    with evidence_stage("reference"):
        expected = _reference(model_dir, inputs, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its image"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, MANIFEST["family"], MANIFEST["task"], MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"], max_sequence_length=MANIFEST["max_sequence_length"]))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": prompt, "height": image.shape[0], "width": image.shape[1],
        "pixels": (image.astype(np.float32) / 255).reshape(-1).tolist(), "max_new_tokens": case["max_new_tokens"]}
        for image, prompt in inputs]))
    with evidence_stage("native"):
        capture = [str(native_build / "test_git_task_contract"), str(bundle), str(requests), str(tmp_path)]
        boundary = subprocess.run(capture, check=True, text=True, capture_output=True, timeout=180)
        record_evidence("commands", {"argv": capture})
        source_ids = json.loads(boundary.stdout.strip().splitlines()[-1])
        command = [str(native_build / "test_git_sdk_cpp"), str(bundle), str(runtime), str(requests)]
        output = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(output.stdout.strip().splitlines()[-1])
        assert len(source_ids) == len(actual)
        for row, ids in zip(actual, source_ids, strict=True):
            row["source_ids"] = ids
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for index, (native, reference) in enumerate(zip(actual, expected)):
            pixels = np.fromfile(tmp_path / f"pixels-{index}.f32", dtype=np.float32).reshape(reference["pixel_values"].shape)
            np.testing.assert_allclose(pixels, reference["pixel_values"], atol=2e-6, rtol=0)
            assert reference["token_ids"] and reference["text"].strip()
            assert native == {field: reference[field] for field in ("source_ids", "token_ids", "text")}
        assert actual[0] == actual[-1]

    command = [os.environ["TRTMC_BINARY"], "run", str(bundle), "--runtime-root", str(runtime),
               "--image", str(fixture), "--prompt", case["test_prompt"],
               "--max-new-tokens", str(case["max_new_tokens"])]
    with evidence_stage("cli"):
        cli = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
        caption = json.loads(cli.stdout.strip().splitlines()[-1])
        assert caption["text"] == expected[2]["text"] and caption["token_ids"] == expected[2]["token_ids"]
        record_evidence("commands", {"argv": command})
