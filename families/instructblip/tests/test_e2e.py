# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned InstructBLIP checkpoint -> TensorRT bundle -> native Task -> exact image-conditioned text."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
# Every manifest pins the same checkpoint; the fp32 manifest names it.
MANIFEST = next(m for m in MANIFESTS if m["name"] == "instructblip-flan-t5-xl")
assert all((m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"]) for m in MANIFESTS)
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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
    for manifest, case in CASES.values():
        if model_filters and not model_filters.intersection({"instructblip", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select InstructBLIP E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_INSTRUCTBLIP_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _images():
    from PIL import Image, ImageDraw

    images = []
    for index, (width, height) in enumerate([(320, 240), (241, 319)]):
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        bounds = (width // 5, height // 5, width * 4 // 5, height * 4 // 5)
        if index == 0:
            draw.rectangle(bounds, fill=(230, 20, 20), outline="black", width=3)
        else:
            draw.ellipse(bounds, fill=(20, 40, 230), outline="black", width=3)
        images.append(image)
    return [images[0], images[1], images[1], images[0]]


def _reference(root, images, prompts, limit):
    import torch
    from transformers import AutoProcessor, InstructBlipForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(root, trust_remote_code=False, use_fast=False)
    model = InstructBlipForConditionalGeneration.from_pretrained(root, torch_dtype=torch.float32,
        attn_implementation="eager", trust_remote_code=False).cuda().eval()
    assert model.language_model.lm_head.weight.data_ptr() != model.language_model.shared.weight.data_ptr()
    expected, pixels = [], []
    for image, prompt in zip(images, prompts):
        inputs = processor(images=image, text=prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=limit, do_sample=False, num_beams=1)
        assert generated[0, 0].item() == model.config.text_config.decoder_start_token_id
        tokens = generated[0].tolist()[1:]
        expected.append({"token_ids": tokens,
            "text": processor.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            "text_ids": processor.tokenizer.encode(prompt), "qformer_ids": processor.qformer_tokenizer.encode(prompt)})
        assert inputs.input_ids[0].tolist() == [model.config.image_token_index] * model.config.num_query_tokens + expected[-1]["text_ids"]
        pixels.append(inputs.pixel_values.cpu().numpy())
    del model, inputs, generated
    torch.cuda.empty_cache()
    return expected, pixels


def _check_tokenizers(root, consumer, tmp_path):
    from transformers import AutoProcessor
    from families.instructblip.model import tokenizer_bytes

    texts = ["What color is the large object?", "NASA'S isn't ordinary.",
             "Café cafe\u0301 中文かな 한국어", " A\tB\n\nC / 42! 😀", "<extra_id_0> answer", "K", "K", ""]
    texts.extend(["\u08e2", "\u0378", "\ue000", "a\u200db", "a\U0002b825b",
                  "<extra_id_0>" * 4 + " answer"])
    tokenizer, qformer = tokenizer_bytes(root)
    text_path, word_path, requests = (tmp_path / name for name in ("text-tokenizer.json", "qformer-tokenizer.json", "tokenizer-texts.json"))
    text_path.write_bytes(tokenizer)
    word_path.write_bytes(qformer)
    requests.write_text(json.dumps(texts, ensure_ascii=False))
    completed = subprocess.run([str(consumer), str(text_path), str(word_path), str(requests)],
                               check=True, capture_output=True, text=True, timeout=60)
    actual = json.loads(completed.stdout)
    processor = AutoProcessor.from_pretrained(root, trust_remote_code=False, use_fast=False)
    expected = []
    for text in texts:
        ids = processor.tokenizer.encode(text)
        expected.append({"text_ids": ids, "qformer_ids": processor.qformer_tokenizer.encode(text),
            "decoded": processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)})
    assert actual == expected


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    import numpy as np

    from families.instructblip.tests.graph_check import check_graph

    assert case["reference_precision"] == "fp32"
    check_graph()
    root = _checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "instructblip_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "instructblip_e2e"
    assert consumer.is_file()
    _check_tokenizers(root, consumer, tmp_path)
    images = _images()
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"], "model_dir": str(root)})
    with evidence_stage("reference"):
        expected, pixels = _reference(root, images, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its image"
    assert expected[1]["token_ids"] != expected[2]["token_ids"], "reference must respond to its instruction"
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(root, bundle, manifest["family"], manifest["task"], manifest["precision"],
            max_sequence_length=manifest["max_sequence_length"], tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization")))
    requests = []
    for index, (image, prompt) in enumerate(zip(images, prompts)):
        path = tmp_path / f"image{index}.f32"
        (np.asarray(image).astype(np.float32) / 255).tofile(path)
        requests.append({"pixels": str(path), "height": image.height, "width": image.width,
                         "prompt": prompt, "max_new_tokens": case["max_new_tokens"]})
    request_path = tmp_path / "requests.json"
    request_path.write_text(json.dumps(requests))
    prefix = tmp_path / "native"
    command = [str(consumer), str(bundle), str(runtime), str(request_path), str(prefix)]
    record_evidence("commands", {"argv": command})
    with evidence_stage("native"):
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert actual == expected
        assert actual[0] == actual[-1]
        for index, expected_pixels in enumerate(pixels):
            native_pixels = np.fromfile(str(prefix) + f"{index}.pixels", dtype=np.float32).reshape(expected_pixels.shape)
            np.testing.assert_allclose(native_pixels, expected_pixels, atol=case["pixel_atol"], rtol=0)
