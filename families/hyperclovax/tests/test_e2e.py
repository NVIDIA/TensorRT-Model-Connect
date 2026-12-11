# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned HyperCLOVAX checkpoint -> TensorRT bundle -> native Task -> exact greedy tokens."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/hyperclovax-14b.json").read_text())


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
        if model_filters and not model_filters.intersection({"hyperclovax", MANIFEST["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select HyperCLOVAX E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_HYPERCLOVAX_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, HyperCLOVAXForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    generation = json.loads((model_dir / "generation_config.json").read_text())
    model = HyperCLOVAXForCausalLM.from_pretrained(model_dir, dtype=torch.float32,
        trust_remote_code=False, attn_implementation="eager").cuda().eval()
    stop_ids = {model.config.eos_token_id}
    for marker in generation.get("stop_strings", ()):
        encoded = tokenizer.encode(marker, add_special_tokens=False)
        assert len(encoded) == 1
        stop_ids.add(encoded[0])
    results = []
    for prompt in prompts:
        sequence = tokenizer.encode(prompt) or [model.config.bos_token_id]
        source = list(sequence)
        generated = []
        for _ in range(max_new_tokens):
            ids = torch.tensor([sequence], device="cuda")
            with torch.inference_mode():
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                               logits_to_keep=1).logits[0, -1]
            token = int(logits.argmax())
            generated.append(token)
            if token in stop_ids:
                break
            sequence.append(token)
        results.append({"source_ids": source, "token_ids": generated,
            "text": tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)})
    del model, logits, ids
    torch.cuda.empty_cache()
    return results


def _native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    build_root = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve()
    explicit = os.environ["TRTMC_BINARY"]
    binary = Path(explicit).resolve()
    helpers = ("hyperclovax_tokenizer", "test_hyperclovax_sdk_c", "test_hyperclovax_sdk_cpp")
    cache = build_root / "CMakeCache.txt"
    writable = cache.is_file() and os.access(cache, os.W_OK) and os.access(build_root, os.W_OK)
    if writable:
        targets = list(helpers)
        if binary == build_root / "trtmc":
            targets.append("trtmc")
        command = ["cmake", "--build", str(build_root), "--target", *targets]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    if not binary.is_file() and Path(explicit).name == explicit:
        located = shutil.which(explicit)
        if located:
            binary = Path(located).resolve()
    assert binary.is_file() and os.access(binary, os.X_OK), f"missing executable: {binary}"
    for lib in ("libtrtmc_model_hyperclovax.so", "libtrtmc_backend_trt.so"):
        assert (runtime / lib).is_file(), f"missing runtime library: {lib}"
    paths = []
    for name in helpers:
        candidates = (build_root / name,) if writable else (
            build_root / name, runtime / name, runtime / "bin" / name
        )
        executable = next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)
        assert executable is not None, f"missing HyperCLOVAX helper: {name}"
        paths.append(executable)
    return runtime, binary, *paths


def _check_native_tokenizer(model_dir, tokenizer_executable, tmp_path):
    from transformers import AutoTokenizer
    from families.hyperclovax.model import tokenizer_bytes

    texts = ["The capital of France is", "NASA'S isn't an ordinary contraction.",
             "Café e\u0301 1234567890 中文かな 한국어", " A\tB\n\nC / 42! 😀",
             "<|begin_of_text|>Hello<|end_of_text|>", ""]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    encoded = tmp_path / "initialized-tokenizer.json"
    encoded.write_bytes(tokenizer_bytes(model_dir))
    command = [str(tokenizer_executable), str(encoded), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


def test_official_checkpoint_e2e(case_name, tmp_path):
    case = next(item for item in MANIFEST["testcases"] if item["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    with evidence_stage("native_helpers"):
        runtime, binary, tokenizer_executable, c_consumer, consumer = _native_paths()
    from families.hyperclovax.tests.decoder_check import check_cached_decoder
    check_cached_decoder()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "hyperclovax"
    _check_native_tokenizer(model_dir, tokenizer_executable, tmp_path)
    prompts = [case["test_prompt"], *case["additional_prompts"], case["test_prompt"]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_HYPERCLOVAX_MODEL_DIR"):
        checkpoint.update(
            source="hub_snapshot", hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint)
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, MANIFEST["family"], MANIFEST["task"],
                           MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"]))
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "source_ids": source["source_ids"],
                                     "max_new_tokens": case["max_new_tokens"]}
                                    for text, source in zip(prompts, expected, strict=True)]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        for native, reference in zip(actual, expected):
            assert reference["token_ids"]
            assert native == {"text": reference["text"], "token_ids": reference["token_ids"]}
        assert actual[0] == actual[-1]
        c_command = [str(c_consumer), str(bundle), str(runtime),
                     prompts[0], str(case["max_new_tokens"])]
        c_result = subprocess.run(c_command, check=True, capture_output=True, timeout=600)
        id_line, text = c_result.stdout.split(b"\n", 1)
        assert [int(value) for value in id_line.split()] == expected[0]["token_ids"]
        assert text.decode("utf-8") == expected[0]["text"]
        record_evidence("commands", {"argv": c_command})
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]
