# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned FalconH1 checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/falcon-h1-tiny-90m.json").read_text())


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
        if model_filters and not model_filters.intersection({"falcon_h1", MANIFEST["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select FalconH1 E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_FALCON_H1_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, FalconH1ForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = FalconH1ForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, temperature=1.0, top_p=1.0, top_k=1,
                                    max_new_tokens=max_new_tokens,
                                    pad_token_id=model.config.pad_token_id or model.config.eos_token_id)
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        results.append({"source_ids": inputs.input_ids[0].tolist(), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    return results


def _check_native_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer

    texts = ["The capital of France is", "NASA'S isn't -- a!? contraction_(x).",
             "Café e\u0301 1234567890 中文かな 한국어", " A\tB\n\nC / 42! 😀",
             "<|begin_of_text|>Hello<|end_of_text|>", ""]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    command = [str(native_build / "falcon_h1_tokenizer"), str(model_dir / "tokenizer.json"), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    from families.falcon_h1.tests.decoder_check import check_cached_decoder
    check_cached_decoder()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "falcon_h1"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime)).resolve()
    if (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK):
        helper_build = ["cmake", "--build", str(native_build), "--target", "test_falcon_h1_sdk_cpp"]
        with evidence_stage("native_helpers"):
            record_evidence("commands", {"argv": helper_build})
            subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ.get("TRTMC_BINARY", native_build / "trtmc")).resolve()
    consumer = native_build / "test_falcon_h1_sdk_cpp"
    for executable in (consumer, native_build / "test_falcon_h1_sdk_c", native_build / "falcon_h1_tokenizer", binary):
        assert executable.is_file() and os.access(executable, os.X_OK), f"missing native executable: {executable}"
    _check_native_tokenizer(model_dir, native_build, tmp_path)
    assert (runtime / "libtrtmc_model_falcon_h1.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    prompts = [case["prompt"], *case["additional_prompts"], case["prompt"]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_FALCON_H1_MODEL_DIR"):
        checkpoint.update(
            source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint)
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"])
    assert expected[1]["token_ids"][-1] == 228 and len(expected[1]["token_ids"]) < case["max_new_tokens"]
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, MANIFEST["family"], MANIFEST["task"],
                           MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    texts = tmp_path / "prefixes.json"
    texts.write_text(json.dumps(prompts))
    tokenizer_command = [str(native_build / "falcon_h1_tokenizer"), str(bundle), str(texts), "--bundle"]
    tokenizer_result = subprocess.run(tokenizer_command, check=True, capture_output=True, text=True, timeout=60)
    prefixes = json.loads(tokenizer_result.stdout)
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "source_ids": ids, "max_new_tokens": case["max_new_tokens"]}
                                    for text, ids in zip(prompts, prefixes, strict=True)]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            assert native == reference
        assert actual[0] == actual[-1]
        for prompt, reference in zip(prompts[:2], expected[:2], strict=True):
            command = [str(native_build / "test_falcon_h1_sdk_c"), str(bundle), str(runtime),
                       prompt, str(case["max_new_tokens"])]
            result = subprocess.run(command, check=True, capture_output=True, timeout=180)
            ids, text = result.stdout.split(b"\n", 1)
            assert list(map(int, ids.split())) == reference["token_ids"]
            assert text.decode("utf-8") == reference["text"]
            record_evidence("commands", {"argv": command})
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]
