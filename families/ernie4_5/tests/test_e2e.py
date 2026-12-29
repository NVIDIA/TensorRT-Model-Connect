# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned ERNIE 4.5 checkpoint -> TensorRT bundle -> native Task -> greedy tokens.

An fp32 case must reproduce the FP32 ``transformers`` greedy tokens exactly. A bf16 case is
teacher-forced instead: the bundle's engine is fed the FP32 ``transformers`` greedy tokens one
step at a time, like the native runtime, for ``prompts`` and ``teacher_forced_prompts``. At every
step the engine is scored against the FP32 logits of the same prefix (case fields):

* ``teacher_forced_top1_min``: the share of steps where the engine picks the FP32 token;
* ``teacher_forced_kl_mean``: the mean KL(FP32 || engine).

The native runtime runs ``prompts`` greedily and must pick the engine's token at every step while
its text still follows the FP32 tokens. A free-running bf16 continuation may leave the FP32 text
after one near tie, so its later tokens are not compared.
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
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    parameters = []
    for manifest, case in CASES.values():
        if variant is not None and (manifest["precision"], "none") != variant:
            continue
        if model_filters and not model_filters.intersection({"ernie4_5", manifest["name"], case["name"]}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select ERNIE 4.5 E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    path = os.environ.get("TRTMC_ERNIE4_5_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, Ernie4_5ForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = Ernie4_5ForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
    ).cuda().eval()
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


def _check_rotary_boundary():
    import numpy as np
    import tensorrt as trt
    import torch
    from transformers.models.ernie4_5.modeling_ernie4_5 import apply_rotary_pos_emb
    from families.ernie4_5.model import Graph, rotary_tables

    heads, width, position = 4, 128, 17
    query = torch.from_numpy(np.random.default_rng(2027).standard_normal((1, heads * width), dtype=np.float32)).cuda()
    tables = [table[position].reshape(1, 1, width) for table in rotary_tables(128, width, 500000.0)]
    expected, _ = apply_rotary_pos_emb(query.reshape(1, heads, 1, width),
        query.reshape(1, heads, 1, width), *(torch.from_numpy(table).cuda() for table in tables))
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    graph = Graph(network, {"head_dim": width}, {}, 128)
    source = network.add_input("query", trt.float32, (1, heads * width))
    output = graph.rotate(source, heads, *(graph.constant(table) for table in tables))
    output.name = "rotated"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, options)
    assert plan is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    actual = torch.empty_like(query)
    assert context.set_tensor_address("query", query.data_ptr())
    assert context.set_tensor_address("rotated", actual.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected.reshape_as(actual), rtol=1e-6, atol=1e-6)


def _build(model_dir, bundle, manifest):
    build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"], manifest["precision"],
                       max_sequence_length=manifest["max_sequence_length"],
                       tensor_parallel_size=manifest["tensor_parallel_size"]))


@covers_variant(precision="fp32")
def test_official_checkpoint_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


@covers_variant(precision="bf16")
def test_bf16_checkpoint_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


def _check_case(case_name, tmp_path):
    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    _check_rotary_boundary()
    model_dir = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(model_dir))[0] == "ernie4_5"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = ["cmake", "--build", str(native_build), "--target", "ernie4_5_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_ernie4_5.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "ernie4_5_e2e"
    assert consumer.is_file()
    prompts = [*case["prompts"], case["prompts"][0]]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_ERNIE4_5_MODEL_DIR"):
        checkpoint.update(
            source="hub_snapshot", hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"]
        )
    record_evidence("checkpoint", checkpoint)
    bundle = tmp_path / manifest["bundle"]
    if manifest["precision"] != "fp32":
        with evidence_stage("build"):
            _build(model_dir, bundle, manifest)
        _check_teacher_forced(model_dir, bundle, consumer, runtime, manifest, case)
        return
    with evidence_stage("reference"):
        expected = _reference(model_dir, prompts, case["max_new_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    record_evidence("reference", expected)
    with evidence_stage("build"):
        _build(model_dir, bundle, manifest)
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
        assert actual[0] == actual[2]
    # Also exercise application dispatch through the ordinary native CLI.
    command = [str(binary), "run", str(bundle), "--runtime-root", str(runtime),
               "--prompt", prompts[0], "--max-new-tokens", str(case["max_new_tokens"])]
    result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=180)
    record_evidence("commands", {"argv": command})
    assert json.loads(result.stdout.strip().splitlines()[-1])["token_ids"] == expected[0]["token_ids"]


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        section = json.loads(built.read(header_size))["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _reference_continuations(model_dir, prompts, max_new_tokens):
    """FP32 ``transformers`` greedy tokens per prompt and the FP32 logits that chose them."""
    import gc

    import torch
    from transformers import AutoTokenizer, Ernie4_5ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    matmul_tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        model = Ernie4_5ForCausalLM.from_pretrained(
            model_dir, dtype=torch.float32, trust_remote_code=False, attn_implementation="eager",
        ).cuda().eval()
        result = []
        for prompt in prompts:
            inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
            prompt_ids = inputs.input_ids[0].tolist()
            with torch.inference_mode():
                output = model.generate(**inputs, do_sample=False, num_beams=1, temperature=1.0, top_p=1.0,
                                        top_k=1, max_new_tokens=max_new_tokens,
                                        eos_token_id=model.config.eos_token_id,
                                        pad_token_id=model.config.pad_token_id)
                tokens = output[0, len(prompt_ids):].tolist()
                ids = torch.tensor([prompt_ids + tokens[:-1]], device="cuda")
                logits = model(input_ids=ids).logits[0, len(prompt_ids) - 1:].float().cpu()
            result.append((prompt_ids, tokens, logits))
        del model
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul_tf32, cudnn_tf32
    gc.collect()
    torch.cuda.empty_cache()
    return tokenizer, result


def _engine_logits(bundle, sequences):
    """The bundle's engine fed ``prompt + forced[:-1]`` one token at a time.

    Driven like the native runtime: zeroed KV cache per sequence and ``present`` copied into
    ``past`` after each step. Returns the logits rows from the last prompt token on.
    """
    import gc

    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(
        _read_section(bundle, "decoder.plan"))
    context = engine.create_execution_context()
    types = {trt.float32: torch.float32, trt.int32: torch.int32}
    tensors = {}
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        tensors[name] = torch.zeros(tuple(engine.get_tensor_shape(name)),
                                    dtype=types[engine.get_tensor_dtype(name)], device="cuda")
        context.set_tensor_address(name, tensors[name].data_ptr())
    pairs = [(tensor, tensors["present_" + name.removeprefix("past_")])
             for name, tensor in tensors.items() if name.startswith("past_")]
    assert pairs and tensors["logits"].numel() == tensors["logits"].shape[-1]
    stream = torch.cuda.current_stream()
    result = []
    for prompt_ids, forced in sequences:
        for past, _ in pairs:
            past.zero_()
        rows = []
        for position, token in enumerate(prompt_ids + forced[:-1]):
            tensors["input_ids"].fill_(token)
            tensors["position"].fill_(position)
            assert context.execute_async_v3(stream.cuda_stream)
            for past, present in pairs:
                past.copy_(present)
            if position >= len(prompt_ids) - 1:
                rows.append(tensors["logits"].reshape(-1).clone())
        stream.synchronize()
        result.append(torch.stack(rows).cpu())
    del context, engine, tensors, pairs
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _teacher_forced_scores(expected, actual):
    """Per forced step: FP32 gap of the engine's pick, top-1 agreement and KL(FP32 || engine)."""
    import torch

    picks = actual.argmax(-1)
    gaps = (expected.max(-1).values - expected.gather(-1, picks[:, None])[:, 0]).tolist()
    agree = (picks == expected.argmax(-1)).tolist()
    target = torch.log_softmax(expected.double(), -1)
    kl = (target.exp() * (target - torch.log_softmax(actual.double(), -1))).sum(-1)
    return gaps, agree, picks.tolist(), kl.tolist()


def _check_teacher_forced(model_dir, bundle, consumer, runtime, manifest, case):
    """Feed the FP32 greedy tokens through the bundle's engine and score every step."""
    import torch

    thresholds = {key: float(case[key]) for key in ("teacher_forced_top1_min", "teacher_forced_kl_mean")}
    record_evidence("thresholds", thresholds)
    label = manifest["precision"]
    prompts = [*case["prompts"], *case.get("teacher_forced_prompts", ())]
    requests = bundle.parent / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "max_new_tokens": case["max_new_tokens"]}
                                   for text in case["prompts"]]))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(requests)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        native = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", native)
    with evidence_stage("reference"):
        tokenizer, references = _reference_continuations(model_dir, prompts, case["max_new_tokens"])
    with evidence_stage("runtime"):
        engine_rows = _engine_logits(bundle, [(ids, tokens) for ids, tokens, _ in references])
    gaps, agree, kl = [], [], []
    for index, (prompt, (prompt_ids, tokens, expected), actual) in enumerate(
            zip(prompts, references, engine_rows)):
        with evidence_stage("compare"):
            assert actual.shape == expected.shape and torch.isfinite(actual).all()
        step_gaps, step_agree, picks, step_kl = _teacher_forced_scores(expected, actual)
        record_evidence("reference", {
            "mode": "hf_transformers_fp32_teacher_forced", "prompt": prompt, "token_ids": tokens,
            "text": tokenizer.decode(tokens, skip_special_tokens=True), "engine_picks": picks,
            "fp32_gaps": step_gaps, "kl": step_kl})
        note = ""
        if index < len(native):
            # While the runtime follows the FP32 prefix it must pick what the forced engine picks.
            item = native[index]
            assert item["source_ids"] == prompt_ids and item["token_ids"] and item["text"].strip()
            native_ids = item["token_ids"]
            shared = next((i for i, (a, b) in enumerate(zip(native_ids, tokens)) if a != b),
                          min(len(native_ids), len(tokens)))
            compared = min(shared + 1, len(native_ids), len(picks))
            with evidence_stage("compare"):
                assert native_ids[:compared] == picks[:compared], (prompt, native_ids, picks)
            note = f"; native runtime follows FP32 for {shared} tokens"
        print(f"ERNIE 4.5 {label} {prompt!r}: {len(tokens)} steps, top-1 {sum(step_agree)}/{len(step_agree)}, "
              f"KL mean {sum(step_kl) / len(step_kl):.4f} max {max(step_kl):.4f}{note}")
        gaps += step_gaps
        agree += step_agree
        kl += step_kl
    top1, kl_mean = sum(agree) / len(agree), sum(kl) / len(kl)
    print(f"ERNIE 4.5 {label} teacher-forced over {len(kl)} steps: top-1 {top1:.4f}, KL mean {kl_mean:.4f}, "
          f"largest FP32 gap of an engine pick {max(gaps):.3f}")
    record_evidence("metrics", {"top1_agreement": top1, "kl_mean": kl_mean, "max_fp32_gap": max(gaps)})
    with evidence_stage("compare"):
        assert top1 >= thresholds["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
        assert kl_mean <= thresholds["teacher_forced_kl_mean"], f"KL mean {kl_mean:.4f}"
