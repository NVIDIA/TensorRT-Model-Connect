# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned GPT-J checkpoint -> TensorRT bundle -> native Task -> greedy tokens.

The FP32 bundle must generate exactly the greedy token IDs and text of the FP32
Transformers model. A case with ``logit_margin`` (fp16 and quantized bundles, whose rounding
can flip a near tie) instead requires every generated token to be within that margin of the
FP32 model's largest logit given the same prefix.
"""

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
MANIFEST = next(manifest for manifest in MANIFESTS if manifest["name"] == "gpt-j-6b")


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
    for manifest, case in [(manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]]:
        if model_filters and not model_filters.intersection({"gptj", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select GPT-J E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_GPTJ_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _model(model_dir):
    import torch
    from transformers import AutoTokenizer, GPTJForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = GPTJForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
    return tokenizer, model


def _margins(model, source_ids, token_ids):
    """Per generated token: the FP32 model's largest logit minus the logit of that token."""
    import torch

    ids = torch.tensor([source_ids + token_ids], device="cuda")
    with torch.inference_mode():
        logits = model(ids).logits[0, len(source_ids) - 1:-1].float()
    chosen = logits.gather(1, torch.tensor(token_ids, device="cuda")[:, None])[:, 0]
    return (logits.max(-1).values - chosen).tolist()


def _reference(tokenizer, model, prompts, max_new_tokens):
    import torch

    results = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, num_beams=1, temperature=1.0, top_p=1.0, top_k=1,
                                    max_new_tokens=max_new_tokens,
                                    eos_token_id=model.config.eos_token_id,
                                    pad_token_id=model.config.pad_token_id)
        ids = output[0, inputs.input_ids.shape[1]:].tolist()
        results.append({"source_ids": inputs.input_ids[0].tolist(), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)})
    return results


def native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    configured = (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK)
    helper = native_build / "gptj_e2e"
    targets = [helper.name]
    if explicit := os.environ.get("TRTMC_BINARY"):
        binary = Path(explicit).resolve()
    elif native_build != runtime and (runtime / "trtmc").is_file():
        binary = runtime / "trtmc"
    else:
        binary = native_build / "trtmc"
        targets.append("trtmc")
    if configured:
        command = ["cmake", "--build", str(native_build), "--target", *targets]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    for exe in (binary, helper):
        assert exe.is_file() and os.access(exe, os.X_OK), f"missing native executable: {exe}"
    return runtime, binary, helper


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = next((manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]
                          if case["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    from families.gptj.tests.decoder_check import check_cached_decoder
    check_cached_decoder(manifest["precision"])
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "gptj"
    with evidence_stage("native_helpers"):
        runtime, binary, consumer = native_paths()
    assert (runtime / "libtrtmc_model_gptj.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    assert case["prompt"] == case["prompts"][0]
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"],
                                    "hf_revision": manifest["hf_revision"]})
    tokenizer, model = _model(model_dir)
    with evidence_stage("reference"):
        expected = _reference(tokenizer, model, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    record_evidence("reference", expected)
    margin = case.get("logit_margin")
    if margin is None:
        del model
    else:
        model.cpu()  # the GPU holds the engine during the build and the native run
    import torch
    torch.cuda.empty_cache()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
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
        if margin is None:
            for native, reference in zip(actual, expected):
                assert reference["token_ids"] and reference["text"].strip()
                assert native == reference
        else:
            model.cuda()
            for native, reference in zip(actual, expected):
                assert native["source_ids"] == reference["source_ids"]
                assert len(native["token_ids"]) == len(reference["token_ids"])
                gaps = _margins(model, native["source_ids"], native["token_ids"])
                same = sum(a == b for a, b in zip(native["token_ids"], reference["token_ids"]))
                print(f"GPT-J logit margin: largest gap {max(gaps):.4g} (bound {margin}), "
                      f"{same}/{len(gaps)} tokens equal to the FP32 greedy tokens")
                assert max(gaps) <= margin, gaps
        assert actual[0] == actual[2]
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == actual[0]["token_ids"]
