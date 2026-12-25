# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned InstructBLIP checkpoint -> TensorRT bundle -> native Task -> image-conditioned text.

Unquantized bundles must reproduce the Transformers FP32 greedy tokens exactly.
A quantized bundle (``quantization`` in its manifest) is checked against the
FP32 model with the case's ``quantized_thresholds``: the FP32 model, forced
through the native tokens, must rank each native token within
``near_tie_logit_tolerance`` of its top logit, and the bundle's engines, run on
the reference answer, must give a mean KL divergence and a lowest logit cosine
within ``teacher_forced_kl_mean`` and ``teacher_forced_cosine_min``.
"""

import json
import os
from pathlib import Path
import struct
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


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_logits(bundle, pixels, request, sequence):
    """Decoder logits of the bundle's engines fed ``sequence``, with inputs laid out like the runtime."""
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    stream = torch.cuda.current_stream().cuda_stream
    engines = []

    def context(plan):
        engines.append(runtime.deserialize_cuda_engine(_read_section(bundle, plan)))
        outputs = {}
        for index in range(engines[-1].num_io_tensors):
            name = engines[-1].get_tensor_name(index)
            if engines[-1].get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                outputs[name] = torch.empty(tuple(engines[-1].get_tensor_shape(name)), device="cuda")
        return engines[-1].create_execution_context(), outputs

    def bind(execution, tensors):
        for name, tensor in tensors.items():
            assert execution.set_tensor_address(name, tensor.data_ptr()), name

    source, queries = config["source_capacity"], config["num_queries"]
    text_ids, qformer_ids = request["text_ids"], request["qformer_ids"]
    words = torch.full((source - queries,), config["pad_token_id"], dtype=torch.int32, device="cuda")
    words[: len(text_ids)] = torch.tensor(text_ids, dtype=torch.int32)
    source_mask = torch.zeros(source, device="cuda")
    source_mask[: queries + len(text_ids)] = 1
    instruction = torch.zeros(config["qformer_capacity"], dtype=torch.int32, device="cuda")
    instruction[: len(qformer_ids)] = torch.tensor(qformer_ids, dtype=torch.int32)
    instruction_mask = torch.zeros(config["qformer_capacity"], device="cuda")
    instruction_mask[: len(qformer_ids)] = 1
    encoder, encoded = context("encoder.plan")
    bind(encoder, {"pixel_values": torch.from_numpy(pixels).float().cuda().contiguous(),
                   "qformer_ids": instruction, "qformer_mask": instruction_mask, "text_ids": words,
                   "source_mask": source_mask, **encoded})
    assert encoder.execute_async_v3(stream)
    decoder, stepped = context("decoder.plan")
    shape = (config["decoder_capacity"], config["kv_width"])
    past = {f"past_{kind}_{layer}": torch.zeros(shape, device="cuda")
            for layer in range(config["num_layers"]) for kind in "kv"}
    token, position = (torch.zeros(1, dtype=torch.int32, device="cuda") for _ in range(2))
    bind(decoder, {**{name: value for name, value in encoded.items() if name.startswith("cross_")}, **past,
                   "input_ids": token, "position": position, "source_mask": source_mask, **stepped})
    logits = []
    for index, value in enumerate(sequence):
        token.fill_(value)
        position.fill_(index)
        assert decoder.execute_async_v3(stream)
        logits.append(stepped["logits"].reshape(-1).clone())
        for name, tensor in past.items():
            tensor.copy_(stepped["present" + name[4:]])
    torch.cuda.synchronize()
    return torch.stack(logits)


def _quantized_checks(root, bundle, images, prompts, pixels, actual, expected, thresholds):
    """Near-tie gaps of the native tokens and teacher-forced engine metrics, against FP32."""
    import torch
    from transformers import AutoProcessor, InstructBlipForConditionalGeneration

    processor = AutoProcessor.from_pretrained(root, trust_remote_code=False, use_fast=False)
    model = InstructBlipForConditionalGeneration.from_pretrained(root, torch_dtype=torch.float32,
        attn_implementation="eager", trust_remote_code=False).cuda().eval()
    start = model.config.text_config.decoder_start_token_id
    gaps, kls, cosines = [], [], []
    for image, prompt, image_pixels, native, reference in zip(images, prompts, pixels, actual, expected):
        inputs = processor(images=image, text=prompt, return_tensors="pt").to("cuda")

        def logits(tokens):
            ids = torch.tensor([[start, *tokens]], device="cuda")
            with torch.inference_mode():
                return model(**inputs, decoder_input_ids=ids).logits[0, : len(tokens)].float()

        forced = logits(native["token_ids"])
        chosen = forced[torch.arange(len(native["token_ids"])), torch.tensor(native["token_ids"])]
        gaps.extend((forced.max(-1).values - chosen).tolist())
        expected_logits = logits(reference["token_ids"])
        engine = _engine_logits(bundle, image_pixels, reference, [start, *reference["token_ids"][:-1]])
        assert torch.isfinite(engine).all(), "quantized engine logits are nonfinite"
        log_expected = torch.log_softmax(expected_logits.double(), -1)
        log_actual = torch.log_softmax(engine.double(), -1)
        kls.extend((log_expected.exp() * (log_expected - log_actual)).sum(-1).tolist())
        cosines.extend(torch.nn.functional.cosine_similarity(engine, expected_logits, dim=-1).tolist())
    kl = sum(kls) / len(kls)
    return [
        ("largest_gap", max(gaps), "<=", thresholds["near_tie_logit_tolerance"]),
        ("teacher_forced_kl_mean", kl, "<=", thresholds["teacher_forced_kl_mean"]),
        ("teacher_forced_cosine_min", min(cosines), ">=", thresholds["teacher_forced_cosine_min"]),
    ]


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
    quantized = manifest.get("quantization") not in (None, "none")
    if quantized:
        thresholds = case["quantized_thresholds"]
        record_evidence("thresholds", thresholds)
        with evidence_stage("compare"):
            checks = _quantized_checks(root, bundle, images, prompts, pixels, actual, expected, thresholds)
        results = [{"name": name, "actual": value, "operator": operator, "expected": bound,
                    "passed": value <= bound if operator == "<=" else value >= bound}
                   for name, value, operator, bound in checks]
        record_evidence("comparison", results)
        print(f"METRIC {case_name}: {[item['text'] for item in actual]} {results}")
    with evidence_stage("compare"):
        if quantized:
            assert all(result["passed"] for result in results), results
            for native, reference in zip(actual, expected):
                assert native["text"].strip()
                assert {key: native[key] for key in ("text_ids", "qformer_ids")} == {
                    key: reference[key] for key in ("text_ids", "qformer_ids")}
        else:
            assert actual == expected
        assert actual[0] == actual[-1]
        for index, expected_pixels in enumerate(pixels):
            native_pixels = np.fromfile(str(prefix) + f"{index}.pixels", dtype=np.float32).reshape(expected_pixels.shape)
            np.testing.assert_allclose(native_pixels, expected_pixels, atol=case["pixel_atol"], rtol=0)
