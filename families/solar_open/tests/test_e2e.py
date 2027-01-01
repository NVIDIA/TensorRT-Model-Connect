# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned BF16 Solar generation through the public build, Task and CLI.

An unquantized bundle must reproduce the Transformers BF16 greedy tokens and text
exactly. A quantized bundle (``quantization`` in its manifest) is checked against
the same Transformers BF16 reference: the native tokens may leave the reference
only at a near tie (``near_tie_logit_tolerance``), and the bundle's teacher-forced
KL on a fixed text stays below ``teacher_forced_kl_mean`` (``thresholds/<case>.json``).
"""

import gc
import json
import os
from pathlib import Path
import subprocess

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

TESTS = Path(__file__).parent
MANIFEST = json.loads((TESTS / "manifests/solar-open-100b.json").read_text())
QUANTIZED = json.loads((TESTS / "manifests/solar-open-100b-fp8.json").read_text())
CASES = {
    case["name"]: (manifest, case)
    for manifest in (MANIFEST, QUANTIZED)
    for case in manifest["testcases"]
}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for manifest, case in CASES.values():
        if models and not models.intersection({"solar_open", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select Solar Open E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_SOLAR_OPEN_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def check_tokenizer(root, native_build, tmp_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        root, trust_remote_code=MANIFEST["trust_remote_code"], local_files_only=True
    )
    texts = [
        "Hello",
        "",
        "Café café 中文 한국어 K",
        "  hello   world  ",
        "a\n\tb!",
        "1234567890?!",
        "I'm we're he'll I'M",
        "emoji 🐕🎵",
        "<|startoftext|>hello<|endoftext|>",
        "<|mask|>",
        "[gMASK] [CLS]",
        "a\u00a0b\u2003c",
        "▁ hello",
        "hello\u0000world",
    ]
    for system, text in (("", "Hi."), ("Be concise.", "Café")):
        messages = ([dict(role="system", content=system)] if system else []) + [
            dict(role="user", content=text)
        ]
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, default_system_prompt=False
        )
        expected = (
            (
                "<|begin|>system<|content|>## System Prompt\n\n" + system + "<|end|>"
                if system
                else ""
            )
            + "<|begin|>user<|content|>"
            + text
            + "<|end|><|begin|>assistant"
        )
        assert rendered == expected
        texts.append(rendered)
    path, inputs = tmp_path / "tokenizer.json", tmp_path / "texts.json"
    path.write_text(tokenizer.backend_tokenizer.to_str())
    inputs.write_text(json.dumps(texts, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "solar_open_tokenizer"), str(path), str(inputs)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    expected = []
    for text in texts:
        ids = tokenizer.encode(text)
        expected.append(dict(ids=ids, decoded=tokenizer.decode(ids, skip_special_tokens=True)))
    assert json.loads(result.stdout) == expected


def reference(root, case, forced_text=None):
    import torch
    import transformers
    from transformers import AutoTokenizer, SolarOpenForCausalLM

    assert transformers.__version__ == MANIFEST["transformers_version"]
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    free_bytes, _ = torch.cuda.mem_get_info(0)
    gpu_budget = min(140 << 30, free_bytes * 9 // 10)
    model, info = SolarOpenForCausalLM.from_pretrained(
        root,
        dtype=torch.bfloat16,
        local_files_only=True,
        output_loading_info=True,
        attn_implementation="eager",
        device_map="auto",
        max_memory={0: gpu_budget, "cpu": "90GiB"},
        offload_buffers=True,
    )
    assert all(
        not info.get(k)
        for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    )
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    assert model.config.get_text_config()._experts_implementation == "grouped_mm"
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False, local_files_only=True)
    results, steps, forced = [], [], None
    with torch.inference_mode():
        for i, prompt in enumerate(case["prompts"]):
            if case["use_chat_template"][i]:
                messages = (
                    [dict(role="system", content=case["system_prompts"][i])]
                    if case["system_prompts"][i]
                    else []
                ) + [dict(role="user", content=prompt)]
                ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    return_dict=True,
                    default_system_prompt=False,
                ).input_ids
            else:
                ids = tokenizer(prompt, return_tensors="pt").input_ids
            assert 1 <= ids.shape[1] <= 64
            output = model.generate(
                ids.to(model.device),
                max_new_tokens=case["max_new_tokens"][i],
                do_sample=False,
                use_cache=False,
                eos_token_id=[2, 24, 25],
                pad_token_id=2,
                output_logits=True,
                return_dict_in_generate=True,
            )
            tokens = output.sequences[0, ids.shape[1] :].cpu().tolist()
            results.append(
                dict(token_ids=tokens, text=tokenizer.decode(tokens, skip_special_tokens=True))
            )
            steps.append([row[0].float().cpu() for row in output.logits])
        if forced_text is not None:
            forced = tokenizer(forced_text, return_tensors="pt").input_ids
            assert 2 <= forced.shape[1] <= 64
            logits = model(forced.to(model.device), use_cache=False).logits[0].float()
            forced = dict(ids=forced[0].tolist(), log_probs=torch.log_softmax(logits, -1).cpu())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if forced_text is None:
        return results
    return results, steps, forced


def bundle_log_probs(bundle, ids):
    """Log-probabilities of every position, running the bundle's plans like the runtime."""
    import struct

    import tensorrt as trt
    import torch

    from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC

    def section(name):
        with bundle.open("rb") as stream:
            assert stream.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
            (size,) = struct.unpack("<Q", stream.read(8))
            entry = json.loads(stream.read(size))["sections"][name]
            stream.seek(len(BUNDLE_MAGIC) + 8 + size + entry["offset"])
            return stream.read(entry["length"])

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    dtypes = {trt.float32: torch.float32, trt.bfloat16: torch.bfloat16, trt.int32: torch.int32}

    def run(name, inputs):
        engine = runtime.deserialize_cuda_engine(section(name))
        context = engine.create_execution_context()
        outputs = {}
        for key, value in inputs.items():
            assert context.set_input_shape(key, tuple(value.shape))
            assert context.set_tensor_address(key, value.data_ptr())
        for i in range(engine.num_io_tensors):
            key = engine.get_tensor_name(i)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                value = torch.empty(
                    tuple(context.get_tensor_shape(key)),
                    device="cuda",
                    dtype=dtypes[engine.get_tensor_dtype(key)],
                )
                assert context.set_tensor_address(key, value.data_ptr())
                outputs[key] = value
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    n = len(ids)
    with torch.inference_mode():
        hidden = run(
            "embedding.plan", dict(input_ids=torch.tensor([ids], dtype=torch.int32).cuda())
        )
        hidden = hidden["hidden"]
        positions = torch.arange(n, dtype=torch.int32).reshape(1, n).cuda()
        mask = torch.full((n, n), -torch.finfo(torch.bfloat16).max).triu(1)
        mask = mask.to(torch.bfloat16).reshape(1, 1, n, n).cuda()
        for layer in range(48):
            inputs = dict(hidden=hidden, positions=positions, attention_bias=mask)
            hidden = run(f"decoder_{layer}.plan", inputs)["next_hidden"]
        engine = runtime.deserialize_cuda_engine(section("head.plan"))
        logits = []
        for i in range(n):
            context = engine.create_execution_context()
            row = hidden[:, i : i + 1].contiguous()
            value = torch.empty((1, 1, 196608), device="cuda", dtype=torch.float32)
            token = torch.empty((1, 1, 1), device="cuda", dtype=torch.int32)
            assert context.set_input_shape("hidden", tuple(row.shape))
            for key, tensor in (("hidden", row), ("logits", value), ("token", token)):
                assert context.set_tensor_address(key, tensor.data_ptr())
            assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            logits.append(value[0, 0].clone())
        return torch.log_softmax(torch.stack(logits), -1).cpu()


def check_quantized(case, bundle, expected, steps, forced, actual):
    """Near-tie departures from the BF16 tokens and the teacher-forced KL of the bundle."""
    import torch

    thresholds = json.loads((TESTS / "thresholds" / f"{case['name']}.json").read_text())
    thresholds = thresholds["threshold_overrides"]
    gaps = []
    for reference, logits, native in zip(expected, steps, actual):
        for step, token in enumerate(native["token_ids"]):
            if step >= len(reference["token_ids"]) or token == reference["token_ids"][step]:
                continue
            # The prefixes agree up to the first departure; later steps have other prefixes.
            gaps.append(float(logits[step].max() - logits[step][token]))
            break
    log_probs = bundle_log_probs(bundle, forced["ids"])
    assert torch.isfinite(log_probs).all()
    expected_log_probs = forced["log_probs"]
    kl = float((expected_log_probs.exp() * (expected_log_probs - log_probs)).sum(-1)[:-1].mean())
    record_evidence("teacher_forced", dict(kl_mean=kl, gaps=gaps))
    assert max(gaps, default=0.0) <= thresholds["near_tie_logit_tolerance"], gaps
    assert kl <= thresholds["teacher_forced_kl_mean"], kl


def check_small_math():
    from families.solar_open.tests.math_check import check_math

    check_math()


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    quantization = manifest.get("quantization")
    assert case["reference_precision"] == "bf16"
    root, runtime = checkpoint(), Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert resolve_family(load_model_metadata(root))[0] == "solar_open"
    assert (runtime / "libtrtmc_model_solar_open.so").is_file()
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    helper_build = [
        "cmake",
        "--build",
        str(native_build),
        "--target",
        "solar_open_tokenizer",
        "solar_open_e2e",
    ]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    with evidence_stage("reference_math"):
        check_small_math()
    with evidence_stage("tokenizer"):
        check_tokenizer(root, native_build, tmp_path)
    record_evidence("inputs", dict(manifest=manifest, case=case))
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        if quantization:
            expected, steps, forced = reference(root, case, case["teacher_forced_text"])
        else:
            expected = reference(root, case)
    assert expected[0] == expected[-1]
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
                quantization=quantization,
            )
        )
    requests = [
        dict(
            prompt=prompt,
            max_new_tokens=case["max_new_tokens"][i],
            use_chat_template=case["use_chat_template"][i],
            system_prompt=case["system_prompts"][i],
        )
        for i, prompt in enumerate(case["prompts"])
    ]
    if not quantization:
        for i, request in enumerate(requests):
            request.update(
                expected_token_ids=expected[i]["token_ids"], expected_text=expected[i]["text"]
            )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests, ensure_ascii=False))
    with evidence_stage("native"):
        command = [str(native_build / "solar_open_e2e"), str(bundle), str(runtime), str(inputs)]
        # Prefix replay reads the full checkpoint-scale plan set for every token.
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=7200)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    if quantization:
        with evidence_stage("quality"):
            check_quantized(case, bundle, expected, steps, forced, actual)
    else:
        assert actual == expected
    with evidence_stage("cli"):
        command = [
            os.environ["TRTMC_BINARY"],
            "run",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--prompt",
            case["prompts"][0],
            "--max-new-tokens",
            str(case["max_new_tokens"][0]),
            "--temperature",
            "0",
            "--use-chat-template",
            "false",
        ]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=1200)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        assert cli["text"] == actual[0]["text"] and cli["token_ids"] == actual[0]["token_ids"]
        record_evidence("commands", dict(argv=command))
    record_evidence("native", actual)
