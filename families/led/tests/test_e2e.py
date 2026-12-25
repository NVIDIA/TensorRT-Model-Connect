# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned LED checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = {path.name: json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))}
CASES = {case["name"]: (source, case) for source, manifest in MANIFESTS.items() for case in manifest["testcases"]}
# Every manifest uses one checkpoint and one source capacity.
_SOURCES = {(manifest["hf_id"], manifest["hf_revision"], manifest["max_sequence_length"])
            for manifest in MANIFESTS.values()}
assert len(_SOURCES) == 1, _SOURCES
((HF_ID, HF_REVISION, MAX_SEQUENCE_LENGTH),) = _SOURCES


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
    for name, (source, case) in CASES.items():
        if model_filters and not model_filters.intersection({"led", MANIFESTS[source]["name"], name}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select LED E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_LED_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=HF_ID, revision=HF_REVISION, local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, LEDForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = LEDForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt", padding="max_length", max_length=MAX_SEQUENCE_LENGTH).to("cuda")
        global_mask = torch.zeros_like(inputs.input_ids)
        global_mask[:, 0] = 1
        with torch.inference_mode():
            output = model.generate(**inputs, global_attention_mask=global_mask, do_sample=False, num_beams=1,
                                    forced_bos_token_id=None, forced_eos_token_id=None,
                                    max_new_tokens=max_new_tokens,
                                    eos_token_id=model.config.eos_token_id,
                                    pad_token_id=model.config.pad_token_id)
        ids = output[0, 1:].tolist()
        results.append({"source_ids": tokenizer.encode(prompt), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    source, case = CASES[case_name]
    manifest = MANIFESTS[source]
    assert case["reference_precision"] == "fp32"
    from families.led.tests.math_check import check_led_graph
    check_led_graph(manifest["precision"])
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "led"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_led.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "test_led_sdk_cpp"
    assert consumer.is_file()
    prompts = [case["test_prompt"], *case["additional_prompts"], case["test_prompt"]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": HF_ID, "hf_revision": HF_REVISION,
                                    "precision": manifest["precision"]})
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    assert len(expected[2]["source_ids"]) > 512, "exercise a source longer than the one-sided local window"
    assert len(expected[2]["source_ids"]) <= MAX_SEQUENCE_LENGTH
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=MAX_SEQUENCE_LENGTH,
                           tensor_parallel_size=manifest["tensor_parallel_size"]))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "max_new_tokens": case["max_new_tokens"]}
                                   for text in prompts]))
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
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]
