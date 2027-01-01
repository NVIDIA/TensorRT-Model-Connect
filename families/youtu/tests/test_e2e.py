# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Youtu checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFESTS = {manifest["name"]: manifest for manifest in
             (json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json")))}
# The FP32 manifest pins the checkpoint; every manifest uses the same one.
MANIFEST = MANIFESTS["youtu-llm-2b"]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS.values() for case in manifest["testcases"]}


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
        if model_filters and not model_filters.intersection({"youtu", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select Youtu E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    assert all((manifest["hf_id"], manifest["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"])
               for manifest in MANIFESTS.values())
    path = os.environ.get("TRTMC_YOUTU_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"]))


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, YoutuForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = YoutuForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, temperature=1.0, top_p=1.0, top_k=1,
                                    max_new_tokens=max_new_tokens,
                                    eos_token_id=model.config.eos_token_id,
                                    pad_token_id=model.config.pad_token_id or model.config.eos_token_id)
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        results.append({"source_ids": inputs.input_ids[0].tolist(), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    return results


def _check_native_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer

    texts = ["The capital of France is", "NASA'S isn't an ordinary contraction.",
             "Café e\u0301 1234567890 中文かな 한국어", " A\tB\n\nC / 42! 😀",
             "<|begin_of_text|>Hello<|end_of_text|>", ""]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    command = [
        str(native_build / "youtu_tokenizer"), str(model_dir / "tokenizer.json"), str(path),
        str(model_dir / "config.json"),
    ]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    from families.youtu.tests.decoder_check import check_cached_decoder
    check_cached_decoder(manifest["precision"])
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "youtu"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "youtu_e2e", "youtu_tokenizer"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    _check_native_tokenizer(model_dir, native_build, tmp_path)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_youtu.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "youtu_e2e"
    assert consumer.is_file()
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_YOUTU_MODEL_DIR"):
        checkpoint.update(source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"])
    record_evidence("checkpoint", checkpoint)
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=manifest["max_sequence_length"],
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
