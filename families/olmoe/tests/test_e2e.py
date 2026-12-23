# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned OLMoE checkpoint -> TensorRT bundle -> native Task.

An fp32 case without quantization must reproduce the FP32 ``transformers`` greedy tokens
exactly. A bf16 or quantized case is teacher-forced instead: the bundle's engine is fed the FP32
``transformers`` greedy tokens (``teacher_forced_tokens`` per prompt) one step at a time, driven
like the native runtime, for ``prompts`` and ``teacher_forced_prompts``, and every step is scored
against the FP32 logits of the same prefix (case fields ``teacher_forced_top1_min``: share of
steps where the engine picks the FP32 token; ``teacher_forced_kl_mean``: mean KL(FP32 || engine)).
The native runtime runs ``prompts`` greedily and must pick the engine's token at every step while
its text still follows the FP32 tokens; a free-running continuation may leave the FP32 text after
one near tie, so its later tokens are not compared.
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
    for name, (manifest, case) in CASES.items():
        if model_filters and not model_filters.intersection({"olmoe", manifest["name"], name}):
            continue
        if case_filters and name not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select OLMoE E2E explicitly")]
        parameters.append(pytest.param(name, marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    path = os.environ.get("TRTMC_OLMOE_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


def _fp32_reference():
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _reference(model_dir, prompts, max_new_tokens):
    import torch
    from transformers import AutoTokenizer, OlmoeForCausalLM

    _fp32_reference()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = OlmoeForCausalLM.from_pretrained(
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
            forced = torch.tensor([inputs.input_ids[0].tolist() + ids[:-1]], device="cuda")
            logits = model(input_ids=forced).logits[0, inputs.input_ids.shape[1] - 1:].float().cpu()
        results.append({"source_ids": inputs.input_ids[0].tolist(), "token_ids": ids,
                        "text": tokenizer.decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False),
                        "logits": logits})
    return results


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_logits(bundle, sequences):
    """The bundle's decoder fed ``prompt + forced[:-1]`` one token at a time, like the runtime.

    Zeroed cache per sequence, ``present`` copied into ``past`` on the device after each step.
    Returns the logits rows from the last prompt token on, one per forced token.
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
        assert context.set_tensor_address(name, tensors[name].data_ptr())
    pairs = [(tensor, tensors["present_" + name.removeprefix("past_")])
             for name, tensor in tensors.items() if name.startswith("past_")]
    stream = torch.cuda.current_stream()
    result = []
    for prompt_ids, forced in sequences:
        for state, _ in pairs:
            state.zero_()
        rows = []
        for position, token in enumerate(prompt_ids + forced[:-1]):
            tensors["input_ids"].fill_(token)
            tensors["position"].fill_(position)
            assert context.execute_async_v3(stream.cuda_stream)
            for state, present in pairs:
                state.copy_(present)
            if position >= len(prompt_ids) - 1:
                rows.append(tensors["logits"].reshape(-1).clone())
        stream.synchronize()
        result.append(torch.stack(rows).cpu())
    del context, engine, tensors, pairs
    gc.collect()
    torch.cuda.empty_cache()
    return result


def _native(consumer, bundle, runtime, prompts, max_new_tokens, tmp_path):
    requests = tmp_path / "requests.json"
    requests.write_text(json.dumps([{"prompt": text, "max_new_tokens": max_new_tokens} for text in prompts]))
    command = [str(consumer), str(bundle), str(runtime), str(requests)]
    with evidence_stage("native"):
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    return actual


def _check_teacher_forced(model_dir, manifest, case, consumer, bundle, runtime, tmp_path):
    import torch

    thresholds = {key: float(case[key]) for key in ("teacher_forced_top1_min", "teacher_forced_kl_mean")}
    record_evidence("thresholds", thresholds)
    label = manifest.get("quantization") or manifest["precision"]
    prompts = [*case["prompts"], *case.get("teacher_forced_prompts", ())]
    native = _native(consumer, bundle, runtime, case["prompts"], case["max_new_tokens"], tmp_path)
    for payload in native:
        assert payload["token_ids"] and payload["text"].strip()
    with evidence_stage("reference"):
        references = _reference(model_dir, prompts, case["teacher_forced_tokens"])
    engine_rows = _engine_logits(bundle, [(item["source_ids"], item["token_ids"]) for item in references])
    agree, kl = [], []
    for index, (prompt, reference, actual) in enumerate(zip(prompts, references, engine_rows)):
        expected = reference["logits"]
        assert actual.shape == expected.shape and torch.isfinite(actual).all()
        picks = actual.argmax(-1).tolist()
        step_agree = [pick == int(row.argmax()) for pick, row in zip(picks, expected)]
        target = torch.log_softmax(expected.double(), -1)
        step_kl = (target.exp() * (target - torch.log_softmax(actual.double(), -1))).sum(-1).tolist()
        record_evidence("reference", {"mode": "hf_transformers_fp32_teacher_forced", "prompt": prompt,
                                      "token_ids": reference["token_ids"], "text": reference["text"],
                                      "engine_picks": picks, "kl": step_kl})
        note = ""
        if index < len(native):
            # While the runtime follows the FP32 prefix it must pick what the forced engine picks.
            native_ids, tokens = native[index]["token_ids"], reference["token_ids"]
            shared = next((i for i, (a, b) in enumerate(zip(native_ids, tokens)) if a != b),
                          min(len(native_ids), len(tokens)))
            compared = min(shared + 1, len(native_ids), len(picks))
            assert native_ids[:compared] == picks[:compared], (prompt, native_ids, picks)
            note = f"; native runtime follows FP32 for {shared} tokens"
        print(f"OLMoE {label} {prompt!r}: {len(step_kl)} steps, top-1 {sum(step_agree)}/{len(step_agree)}, "
              f"KL mean {sum(step_kl) / len(step_kl):.4f} max {max(step_kl):.4f}{note}")
        agree += step_agree
        kl += step_kl
    top1, kl_mean = sum(agree) / len(agree), sum(kl) / len(kl)
    print(f"OLMoE {label} teacher-forced over {len(kl)} steps: top-1 {top1:.4f}, KL mean {kl_mean:.4f}")
    record_evidence("metrics", {"top1_agreement": top1, "kl_mean": kl_mean})
    assert top1 >= thresholds["teacher_forced_top1_min"], f"top-1 agreement {top1:.4f}"
    assert kl_mean <= thresholds["teacher_forced_kl_mean"], f"KL mean {kl_mean:.4f}"


def test_official_checkpoint_e2e(case_name, tmp_path):
    import gc
    import torch

    manifest, case = CASES[case_name]
    exact = manifest["precision"] == "fp32" and not manifest.get("quantization")
    assert case["reference_precision"] == "fp32"
    from families.olmoe.tests.decoder_check import check_cached_decoder
    check_cached_decoder(manifest["precision"])
    model_dir = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(model_dir))[0] == "olmoe"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "olmoe_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    binary = Path(os.environ["TRTMC_BINARY"])
    assert (runtime / "libtrtmc_model_olmoe.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    consumer = native_build / "olmoe_e2e"
    assert consumer.is_file()
    record_evidence("inputs", {"manifest": manifest, "case": case})
    checkpoint = {"model_dir": str(model_dir), "source": "local_override"}
    if not os.environ.get("TRTMC_OLMOE_MODEL_DIR"):
        checkpoint.update(source="hub_snapshot", hf_id=manifest["hf_id"], hf_revision=manifest["hf_revision"])
    record_evidence("checkpoint", checkpoint)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    if not exact:
        _check_teacher_forced(model_dir, manifest, case, consumer, bundle, runtime, tmp_path)
        return
    prompts = [*case["prompts"], case["prompts"][0]]
    with evidence_stage("reference"):
        expected = [{key: value for key, value in item.items() if key != "logits"}
                    for item in _reference(model_dir, prompts, case["max_new_tokens"])]
        gc.collect()
        torch.cuda.empty_cache()
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its source"
    record_evidence("reference", expected)
    actual = _native(consumer, bundle, runtime, prompts, case["max_new_tokens"], tmp_path)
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
