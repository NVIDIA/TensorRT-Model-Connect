# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Pegasus checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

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
# Case name -> (manifest, case).
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Every manifest uses the same checkpoint.
_CHECKPOINTS = {(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}
assert len(_CHECKPOINTS) == 1, _CHECKPOINTS
((HF_ID, HF_REVISION),) = _CHECKPOINTS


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
        if model_filters and not model_filters.intersection({"pegasus", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select Pegasus E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_PEGASUS_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=HF_ID, revision=HF_REVISION, local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens, max_sequence_length):
    import torch
    from transformers import AutoTokenizer, PegasusForConditionalGeneration

    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = PegasusForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", trust_remote_code=False,
    ).cuda().eval()
    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, max_length=max_sequence_length, truncation=True,
                           padding="max_length", return_tensors="pt").to("cuda")
        source_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token = torch.tensor([[model.config.decoder_start_token_id]], device="cuda")
        output_ids = []
        with torch.inference_mode():
            encoded = model.get_encoder()(**inputs)
            cache = None
            for _ in range(max_new_tokens):
                result = model(encoder_outputs=encoded, attention_mask=inputs.attention_mask,
                               decoder_input_ids=token, past_key_values=cache, use_cache=True)
                assert torch.isfinite(result.logits).all()
                cache = result.past_key_values
                next_id = int(result.logits[0, -1].argmax())
                if next_id == model.config.eos_token_id:
                    break
                output_ids.append(next_id)
                token.fill_(next_id)
        results.append({"source_ids": source_ids, "token_ids": output_ids,
                        "text": tokenizer.decode(output_ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    return results


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case, "prompt": prompts[0], "prompts": prompts})
    assert case["reference_precision"] == "fp32"
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "pegasus"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_pegasus.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    command = ["cmake", "--build", str(native_build), "--target", "pegasus_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    consumer = native_build / "pegasus_e2e"
    assert consumer.is_file()
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": HF_ID, "hf_revision": HF_REVISION,
                                    "precision": manifest["precision"]})
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"], manifest["max_sequence_length"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    record_evidence("reference", {"text": expected[0]["text"], "requests": expected})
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
    record_evidence("native", {"text": actual[0]["text"] if actual else "", "requests": actual})
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"] and reference["text"].strip()
            assert native.keys() == reference.keys()
            assert native["source_ids"] == reference["source_ids"]
            assert native["token_ids"] == reference["token_ids"]
            assert native["text"] == reference["text"]
        assert actual[0] == actual[2]
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]
