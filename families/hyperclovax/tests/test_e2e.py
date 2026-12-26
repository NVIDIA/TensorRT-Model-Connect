# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned HyperCLOVAX checkpoint -> TensorRT bundle -> native Task -> greedy tokens.

An unquantized bundle must reproduce the Transformers FP32 greedy tokens exactly. A
quantized bundle (``quantization`` in its manifest) must give tokens that Transformers FP32,
forced through them, ranks within ``near_tie_logit_tolerance`` of its top logit, and the
bundle's engine, teacher-forced along a Transformers greedy continuation, must stay within
``teacher_forced_kl_mean`` (``thresholds/<case>.json``).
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
# The unquantized manifest names the checkpoint; every manifest pins the same one.
MANIFEST = next(m for m in MANIFESTS if m.get("quantization") in (None, "none"))
assert all((m["hf_id"], m["hf_revision"]) == (MANIFEST["hf_id"], MANIFEST["hf_revision"]) for m in MANIFESTS)
CASES = {case["name"]: (m, case) for m in MANIFESTS for case in m["testcases"]}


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
    for name, (manifest, case) in CASES.items():
        if model_filters and not model_filters.intersection({"hyperclovax", manifest["name"], name}):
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


def _reference(model_dir, prompts, max_new_tokens, forced=None, case=None):
    """Transformers FP32 greedy tokens of each prompt.

    With ``forced`` (one token list per prompt) each result also has the logit gaps of those
    tokens (top logit minus the logit of the token, the model forced through the preceding
    ones). A case with ``teacher_forced_tokens`` also returns the greedy continuation of that
    length to ``teacher_forced_prompt`` and its log-probabilities, for ``_engine_kl``.
    """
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

    def forced_logits(source, tokens, model=model):
        sequence = torch.tensor([source + tokens], device="cuda")
        with torch.inference_mode():
            return model(input_ids=sequence, use_cache=False).logits[0, len(source) - 1:len(source) - 1 + len(tokens)]

    for result, tokens in zip(results, forced or ()):
        logits = forced_logits(result["source_ids"], tokens)
        chosen = logits.gather(1, torch.tensor(tokens, device="cuda")[:, None])[:, 0]
        result["gaps"] = (logits.max(-1).values - chosen).tolist()
    teacher = None
    if case is not None and case.get("teacher_forced_tokens"):
        source = tokenizer.encode(case["teacher_forced_prompt"])
        sequence = list(source)
        for _ in range(case["teacher_forced_tokens"]):
            with torch.inference_mode():
                logits = forced_logits(sequence, [0])
            sequence.append(int(logits[0].argmax()))
        tokens = sequence[len(source):]
        teacher = {"prompt_ids": source, "tokens": tokens,
                   "log_probs": torch.log_softmax(forced_logits(source, tokens).float(), -1).cpu()}
    del model, logits, ids
    torch.cuda.empty_cache()
    return results, teacher


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle, teacher):
    """Mean KL(Transformers FP32 || engine) along the teacher-forced continuation.

    The bundle's decoder runs one token at a time like the native runtime.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(_read_section(bundle, "decoder.plan"))
    context = engine.create_execution_context()
    shape = (config["max_sequence_length"], config["kv_width"])
    cache = {f"past_{kind}_{layer}": torch.zeros(shape, device="cuda")
             for layer in range(config["num_layers"]) for kind in ("k", "v")}
    logits = torch.empty((1, config["vocab_size"]), device="cuda")
    stream = torch.cuda.current_stream()
    log_probs = []
    sequence = teacher["prompt_ids"] + teacher["tokens"][:-1]
    for position, token in enumerate(sequence):
        outputs = {name.replace("past_", "present_"): torch.empty_like(value) for name, value in cache.items()}
        inputs = {**cache, "input_ids": torch.tensor([token], dtype=torch.int32, device="cuda"),
                  "position": torch.tensor([position], dtype=torch.int32, device="cuda")}
        for name, tensor in {**inputs, **outputs, "logits": logits}.items():
            assert context.set_tensor_address(name, tensor.data_ptr())
        assert context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        cache = {name.replace("present_", "past_"): value for name, value in outputs.items()}
        if position >= len(teacher["prompt_ids"]) - 1:
            log_probs.append(torch.log_softmax(logits.reshape(-1), -1))
    actual = torch.stack(log_probs)
    expected = teacher["log_probs"].cuda()
    assert torch.isfinite(actual).all()
    return float((expected.exp() * (expected - actual)).sum(-1).mean())


def _check_native_tokenizer(model_dir, native_build, tmp_path):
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
    command = [str(native_build / "hyperclovax_tokenizer"), str(encoded), str(path)]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=60)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    assert case["reference_precision"] == "fp32"
    from families.hyperclovax.tests.decoder_check import check_cached_decoder
    check_cached_decoder()
    check_cached_decoder(bf16=True)
    model_dir = _checkpoint()
    assert resolve_family(load_model_metadata(model_dir))[0] == "hyperclovax"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = ["cmake", "--build", str(native_build), "--target", "hyperclovax_tokenizer", "hyperclovax_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    _check_native_tokenizer(model_dir, native_build, tmp_path)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_hyperclovax.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "hyperclovax_e2e"
    assert consumer.is_file()
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_HYPERCLOVAX_MODEL_DIR"):
        checkpoint.update(
            source="hub_snapshot", hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint)
    if not quantized:
        with evidence_stage("reference"):
            expected, _ = _reference(model_dir, prompts, case["max_new_tokens"])
        assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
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
    if quantized:
        with evidence_stage("reference"):
            expected, teacher = _reference(model_dir, prompts, case["max_new_tokens"],
                                           [item["token_ids"] for item in actual], case)
        record_evidence("reference", expected)
        thresholds = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())["threshold_overrides"]
        record_evidence("thresholds", thresholds)
        with evidence_stage("compare"):
            kl = _engine_kl(bundle, teacher)
            largest_gap = max(gap for reference in expected for gap in reference["gaps"])
            record_evidence("teacher_forced", {"kl_mean": kl, "largest_gap": largest_gap})
            print(f"hyperclovax {case_name}: largest gap {largest_gap:.3f}, teacher-forced KL {kl:.5f}")
            assert len(actual) == len(expected)
            assert all(native["token_ids"] and native["text"].strip() for native in actual[:3])
            assert largest_gap <= thresholds["near_tie_logit_tolerance"], [r["gaps"] for r in expected]
            assert kl <= thresholds["teacher_forced_kl_mean"], {"teacher_forced_kl_mean": kl}
            assert actual[0] == actual[-1]
    else:
        with evidence_stage("compare"):
            assert len(actual) == len(expected)
            for native, reference in zip(actual, expected):
                assert reference["token_ids"]
                assert native == {"text": reference["text"], "token_ids": reference["token_ids"]}
            assert actual[0] == actual[-1]
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == actual[0]["token_ids"]
