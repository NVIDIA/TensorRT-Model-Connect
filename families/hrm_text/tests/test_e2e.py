# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned HRM-Text checkpoint -> TensorRT bundle -> native Task -> greedy tokens.

The fp16 and FP32 bundles must give exactly the greedy tokens of the FP32 Transformers model. The FP8 bundle must
give them up to a near tie (the first differing token is within a logit tolerance of the reference's best token) and
stay within a teacher-forced KL bound, which detects under-scaled activations.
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
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# All manifests share one checkpoint.
_SOURCES = {(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}
assert len(_SOURCES) == 1, _SOURCES
((HF_ID, HF_REVISION),) = _SOURCES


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
    variant = getattr(metafunc.function, "trtmc_variant", None)
    parameters = []
    for manifest, case in CASES.values():
        if (manifest["precision"], manifest.get("quantization") or "none") != variant:
            continue
        if model_filters and not model_filters.intersection({"hrm_text", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select HRM-Text E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint():
    path = os.environ.get("TRTMC_HRM_TEXT_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=HF_ID, revision=HF_REVISION, local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens, keep_logits=False):
    import torch
    from transformers import AutoTokenizer, HrmTextForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = HrmTextForCausalLM.from_pretrained(model_dir, dtype=torch.float32,
        trust_remote_code=False, attn_implementation="eager").cuda().eval()
    results = []
    for prompt in prompts:
        sequence = tokenizer.encode(prompt) or [model.config.bos_token_id]
        source = list(sequence)
        prefix = len(source)
        generated, step_logits = [], []
        for _ in range(max_new_tokens):
            ids = torch.tensor([sequence], device="cuda")
            token_types = torch.tensor([[1] * prefix + [0] * (len(sequence) - prefix)], device="cuda")
            with torch.inference_mode():
                logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=token_types,
                               use_cache=False, logits_to_keep=1).logits[0, -1]
            token = int(logits.argmax())
            generated.append(token)
            if keep_logits:
                step_logits.append(logits.cpu())
            if token == model.config.eos_token_id:
                break
            sequence.append(token)
        results.append({"source_ids": source, "token_ids": generated,
            "text": tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)})
        if keep_logits:
            results[-1]["step_logits"] = step_logits
    return results


def _forced_log_probs(model_dir, source, tokens):
    """Transformers FP32 log-probabilities of ``tokens`` after the PrefixLM ``source``."""
    import torch
    from transformers import HrmTextForCausalLM

    model = HrmTextForCausalLM.from_pretrained(model_dir, dtype=torch.float32, trust_remote_code=False,
                                               attn_implementation="eager").cuda().eval()
    sequence = source + tokens[:-1]
    ids = torch.tensor([sequence], device="cuda")
    types = torch.tensor([[1] * len(source) + [0] * (len(sequence) - len(source))], device="cuda")
    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), token_type_ids=types,
                       use_cache=False).logits[0, len(source) - 1:]
    return torch.log_softmax(logits.float(), -1).cpu()


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, source, tokens, expected):
    """Mean KL(Transformers FP32 || engine) along ``tokens``; the engine runs one step per token like the runtime."""
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(_read_section(bundle, "model.plan"))
    context = engine.create_execution_context()
    capacity, prefix = config["max_sequence_length"], len(source)
    tensors = {"input_ids": torch.empty(capacity, dtype=torch.int32, device="cuda"),
               "attention_mask": torch.empty(1, capacity, capacity, device="cuda"),
               "last_position": torch.empty(1, dtype=torch.int32, device="cuda"),
               "hidden_states": torch.empty(capacity, engine.get_tensor_shape("hidden_states")[1], device="cuda"),
               "logits": torch.empty(1, config["vocab_size"], device="cuda")}
    for name, tensor in tensors.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    query, key = torch.arange(capacity)[:, None], torch.arange(capacity)[None, :]
    log_probs = []
    for length in range(prefix, prefix + len(tokens)):
        sequence = (source + tokens)[:length]
        ids = torch.full((capacity,), config["pad_token_id"], dtype=torch.int32)
        ids[:length] = torch.tensor(sequence)
        allowed = (key < length) & (((query < prefix) & (key < prefix)) | (key <= query))
        tensors["input_ids"].copy_(ids)
        tensors["attention_mask"].copy_(torch.where(allowed, 0.0, -1e9)[None])
        tensors["last_position"].fill_(length - 1)
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        assert torch.isfinite(tensors["logits"]).all()
        log_probs.append(torch.log_softmax(tensors["logits"][0], -1).cpu())
    actual = torch.stack(log_probs)
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _divergence_gap(native, reference):
    """Reference logit gap of the first native token that differs from the reference (0 if none differs)."""
    for index, (token, wanted) in enumerate(zip(native, reference["token_ids"])):
        if token != wanted:
            logits = reference["step_logits"][index]
            return float(logits.max() - logits[token])
    return 0.0 if native == reference["token_ids"] else float("inf")


def _check_native_tokenizer(model_dir, native_build, tmp_path):
    from transformers import AutoTokenizer

    texts = ["The capital of France is", "NASA'S isn't an ordinary contraction.",
             "Café e\u0301 1234567890 中文かな 한국어", " A\tB\n\nC / 42! 😀",
             "<|begin_of_text|>Hello<|end_of_text|>", ""]
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    path = tmp_path / "tokenizer-texts.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    command = [str(native_build / "hrm_text_tokenizer"), str(model_dir / "tokenizer.json"), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


@covers_variant(precision="fp32")
def test_official_checkpoint_e2e(case_name, tmp_path):
    _run_case(case_name, tmp_path)


@covers_variant(precision="fp16")
def test_official_checkpoint_fp16_e2e(case_name, tmp_path):
    """The fp16 bundle must give exactly the greedy tokens of the FP32 Transformers model."""
    _run_case(case_name, tmp_path)


@covers_variant(precision="fp16", quantization="fp8")
def test_official_checkpoint_fp8_e2e(case_name, tmp_path):
    _run_case(case_name, tmp_path)


def _run_case(case_name, tmp_path):
    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    from families.hrm_text.tests.math_check import check_math
    check_math()
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "hrm_text"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "set TRTMC_NATIVE_BUILD_DIR to a CMake build tree with tests enabled"
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = ["cmake", "--build", str(native_build), "--target", "hrm_text_e2e", "hrm_text_tokenizer"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    _check_native_tokenizer(model_dir, native_build, tmp_path)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_hrm_text.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "hrm_text_e2e"
    assert consumer.is_file()
    # Leave fewer slots than the native default to exercise CLI clamping.
    prefix_tokens = manifest["max_sequence_length"] - case["max_new_tokens"]
    capacity_prompt = " grass" * prefix_tokens
    prompts = [*case["prompts"], case["prompts"][0], capacity_prompt]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_HRM_TEXT_MODEL_DIR"):
        checkpoint.update(source="hub_snapshot", hf_id=HF_ID, hf_revision=HF_REVISION)
    record_evidence("checkpoint", checkpoint)
    quantized = manifest.get("quantization") is not None
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"], keep_logits=quantized)
        logits = [reference.pop("step_logits", None) for reference in expected]
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    assert expected[0]["token_ids"][-1] == 11, "the short answer must exercise EOS stopping"
    assert len(expected[-1]["source_ids"]) == prefix_tokens
    record_evidence("reference", expected)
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
        for native, reference, steps in zip(actual, expected, logits):
            assert reference["token_ids"] and reference["text"].strip()
            if not quantized:
                assert native == reference
                continue
            gap = _divergence_gap(native["token_ids"], {**reference, "step_logits": steps})
            record_evidence("near_tie", {"source_ids": reference["source_ids"], "logit_gap": gap})
            assert gap <= case["near_tie_logit_tolerance"], (native, reference, gap)
        assert actual[0] == actual[-2]
    if quantized:
        with evidence_stage("teacher_forced"):
            forced = case["teacher_forced"]
            for prompt in forced["prompts"]:
                reference = _reference(model_dir, [prompt], forced["tokens"])[0]
                expected_log_probs = _forced_log_probs(model_dir, reference["source_ids"], reference["token_ids"])
                kl = _engine_kl(bundle, reference["source_ids"], reference["token_ids"], expected_log_probs)
                record_evidence("teacher_forced", {"prompt": prompt, "tokens": len(reference["token_ids"]),
                                                   "kl_mean": kl, "bound": forced["kl_mean_max"]})
                assert kl <= forced["kl_mean_max"], {"teacher_forced_kl_mean": kl}
    with evidence_stage("cli"):
        for index, flags in ((0, ["--max-new-tokens", str(case["max_new_tokens"])]), (-1, [])):
            command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
                       "--prompt", prompts[index], *flags]
            record_evidence("commands", {"argv": command})
            result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
            tokens = json.loads(result.stdout.strip().splitlines()[-1])["token_ids"]
            assert tokens == actual[index]["token_ids"]
