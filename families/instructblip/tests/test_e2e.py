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
MANIFEST = json.loads((ROOT / "manifests/instructblip-flan-t5-xl.json").read_text())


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
        if model_filters and not model_filters.intersection({"instructblip", MANIFEST["name"], case["name"]}):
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
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    import numpy as np

    from families.instructblip.tests.graph_check import check_graph

    assert case["reference_precision"] == "fp32"
    check_graph()
    root = _checkpoint()
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    helper_build = ["cmake", "--build", str(native_build), "--target", "instructblip_e2e"]
    explicit_cli = os.environ.get("TRTMC_BINARY")
    cli = Path(explicit_cli or native_build / "trtmc").resolve()
    if not explicit_cli:
        helper_build.append("trtmc")
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
            subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "instructblip_e2e"
    sdk_consumer = native_build / "test_instructblip_sdk_public"
    for helper in (consumer, sdk_consumer, cli):
        assert helper.is_file() and os.access(helper, os.X_OK), f"missing native executable: {helper}"
    _check_tokenizers(root, consumer, tmp_path)
    images = _images()
    from PIL import Image
    asset = Path(__file__).parent / case["test_image"]
    with Image.open(asset) as fixture:
        np.testing.assert_array_equal(np.asarray(fixture.convert("RGB")), np.asarray(images[0]))
    assert case["test_prompt"] == case["prompts"][0]
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence("checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"], "model_dir": str(root)})
    with evidence_stage("reference"):
        expected, pixels = _reference(root, images, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its image"
    assert expected[1]["token_ids"] != expected[2]["token_ids"], "reference must respond to its instruction"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(root, bundle, MANIFEST["family"], MANIFEST["task"], MANIFEST["precision"],
            max_sequence_length=MANIFEST["max_sequence_length"], tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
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
        sdk_result = subprocess.run([str(sdk_consumer), str(bundle), str(runtime), str(request_path)],
                                    check=True, capture_output=True, text=True, timeout=600)
        public = json.loads(sdk_result.stdout.strip().splitlines()[-1])
        assert public == [{key: row[key] for key in ("text", "token_ids")} for row in expected]
        command = [str(cli), "run", str(bundle), "--runtime-root", str(runtime),
                   "--image", str(asset), "--prompt", case["test_prompt"],
                   "--max-new-tokens", str(case["max_new_tokens"])]
        completed_cli = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        cli_output = json.loads(completed_cli.stdout.strip().splitlines()[-1])
        assert {key: cli_output[key] for key in ("text", "token_ids")} == public[0]
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert actual == expected
        assert actual[0] == actual[-1]
        for index, expected_pixels in enumerate(pixels):
            native_pixels = np.fromfile(str(prefix) + f"{index}.pixels", dtype=np.float32).reshape(expected_pixels.shape)
            np.testing.assert_allclose(native_pixels, expected_pixels, atol=case["pixel_atol"], rtol=0)
