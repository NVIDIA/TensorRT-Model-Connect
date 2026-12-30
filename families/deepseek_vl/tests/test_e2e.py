# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact-checkpoint native image-to-text verification through the public CLI.

Unquantized cases must match the Transformers FP32 tokens exactly. FP8 cases
must give the expected word and stay within ``teacher_forced_kl_mean``
(``thresholds/<case>.json``): the KL of the bundle's engines to Transformers
FP32 along a teacher-forced greedy continuation of the same image.
"""

import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from tools.e2e_evidence import record_evidence

from .reference import compare_inputs, generate, teacher_forced

TESTS = Path(__file__).resolve().parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((TESTS / "manifests").glob("*.json"))]
MANIFEST_OF = {case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]}
CASES = {case["name"]: case for manifest in MANIFESTS for case in manifest["testcases"]}


def _selection(config, name):
    return {
        item.strip()
        for value in config.getoption(name, default=[]) or []
        for item in str(value).split(",") if item.strip()
    }


def _require_selected(request, case):
    models = _selection(request.config, "--e2e-model")
    tests = _selection(request.config, "--e2e-testcase")
    whole_family = {"deepseek_vl", *(manifest["hf_id"] for manifest in MANIFESTS)}
    family_names = whole_family | {manifest["name"] for manifest in MANIFESTS}
    file = request.config.getoption("--e2e-models-file", default=None)
    if file:
        models.update(line for raw in Path(file).read_text().splitlines()
                      if (line := raw.strip()) and not line.startswith("#"))
    local_models = family_names | CASES.keys()
    local_prefixes = ("deepseek_vl", "deepseek-vl-1.3b",
                      "deepseek-community/deepseek-vl-1.3b", "deepseek-ai/deepseek-vl-1.3b")
    unknown_models = {name for name in models - local_models if name.startswith(local_prefixes)}
    if unknown_models:
        pytest.fail(f"Unknown DeepSeek-VL E2E model selection: {sorted(unknown_models)}")
    selected_models = CASES.keys() if not models or models.intersection(whole_family) else {
        name for name in CASES if name in models or MANIFEST_OF[name]["name"] in models
    }
    selected_cases = selected_models & tests if tests else selected_models
    if tests and not selected_cases:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and (getattr(item, "originalname", "") or "").endswith("e2e")
        }
        if models.intersection(local_models) or not models and not tests.intersection(collected):
            pytest.fail(f"No testcase matches DeepSeek-VL selection: {sorted(tests)}")
    if case not in selected_cases:
        pytest.skip("Another E2E model or testcase was selected")
    if not models and not tests and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("Select the DeepSeek-VL E2E explicitly")


def _path(env, directory=False):
    value = os.environ.get(env)
    assert value, f"Set {env} to run the DeepSeek-VL checkpoint tests"
    path = Path(value).resolve()
    assert path.is_dir() if directory else path.is_file(), path
    return path


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """One bundle per manifest, built on first use."""
    from huggingface_hub import hf_hub_download

    built = {}

    def bundle(manifest):
        if manifest["name"] in built:
            return built[manifest["name"]]
        config = hf_hub_download(
            manifest["hf_id"], filename="config.json", revision=manifest["hf_revision"], local_files_only=True,
        )
        checkpoint = Path(config).parent
        target = tmp_path_factory.mktemp("deepseek-vl-build") / manifest["bundle"]
        command = [
            sys.executable, "-m", "tensorrt_model_connect", "build", checkpoint,
            "--precision", manifest["precision"], "--max-sequence-length", str(manifest["max_sequence_length"]),
            "--tensor-parallel-size", str(manifest["tensor_parallel_size"]), "--output", target,
        ]
        if manifest.get("quantization"):
            command += ["--quantization", manifest["quantization"]]
        with target.with_suffix(".log").open("w") as log:
            assert subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=10800).returncode == 0, log.name
        built[manifest["name"]] = checkpoint, target
        return built[manifest["name"]]

    return bundle


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_log_probs(bundle, forced):
    """Log-probabilities of the bundle's engines along ``forced``, run like the native pipeline.

    The vision engine encodes the image, its features replace the image tokens
    of the prompt, the decoder prefills the prompt in one call and then takes
    the forced tokens one at a time with the returned K/V as the next past.
    """
    import numpy as np
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {name: runtime.deserialize_cuda_engine(_read_section(bundle, name))
               for name in ("vision.plan", "decoder.plan")}
    contexts = {name: engine.create_execution_context() for name, engine in engines.items()}
    table = np.frombuffer(_read_section(bundle, "embedding.bin"), dtype="<f2").reshape(-1, 2048)
    table = torch.from_numpy(table.copy()).cuda()

    # An empty past (prefill) still needs a valid address, like the native pipeline's.
    placeholder = torch.zeros(1, device="cuda")

    def run(name, inputs):
        engine, context = engines[name], contexts[name]
        for key, tensor in inputs.items():
            context.set_input_shape(key, tuple(tensor.shape))
            context.set_tensor_address(key, tensor.data_ptr() if tensor.numel() else placeholder.data_ptr())
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                outputs[key] = torch.empty(tuple(context.get_tensor_shape(key)), device="cuda")
                context.set_tensor_address(key, outputs[key].data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    ids = torch.tensor(forced["prompt_ids"], device="cuda")
    features = run("vision.plan", {"pixel_values": forced["pixel_values"].cuda()})["image_features"]
    embeddings = table[ids].float()
    embeddings[ids == 100015] = features
    past = torch.zeros(24, 16, 0, 128, device="cuda")
    keys, values, length = past, past.clone(), 0
    log_probs = []
    for rows in [embeddings] + [table[token:token + 1].float() for token in forced["tokens"][:-1]]:
        count = rows.shape[0]
        mask = torch.zeros(count, length + count, device="cuda")
        mask[:, length:] = torch.triu(torch.full((count, count), -1.0e30, device="cuda"), 1)
        outputs = run("decoder.plan", {
            "inputs_embeds": rows.contiguous(),
            "position_ids": torch.arange(length, length + count, dtype=torch.int32, device="cuda"),
            "attention_mask": mask, "past_key": keys, "past_value": values,
        })
        keys, values, length = outputs["present_key"], outputs["present_value"], length + count
        log_probs.append(torch.log_softmax(outputs["logits"].reshape(-1), -1))
    return torch.stack(log_probs)


def _record_comparison(label, native, reference, matches, contracts=None):
    record_evidence("reference_comparison", {
        "label": label,
        "scope": "independent_reference",
        "enforced": True,
        "native": native,
        "reference": reference,
        "checks": [
            {
                "name": name, "label": name.replace("_", " "),
                "scope": scope, "actual": int(passed), "operator": "==", "expected": 1, "passed": passed,
            }
            for scope, checks in (("independent_reference", matches), ("contract", contracts or {}))
            for name, passed in checks.items()
        ],
    })
    assert all(matches.values()), matches
    if contracts:
        assert all(contracts.values()), contracts


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@pytest.mark.parametrize("case_name", list(CASES))
def test_e2e(request, case_name, tmp_path):
    _require_selected(request, case_name)
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    manifest = MANIFEST_OF[case_name]
    quantized = manifest.get("quantization") not in (None, "none")
    checkpoint, model_bundle = request.getfixturevalue("bundles")(manifest)
    binary = _path("TRTMC_BINARY")
    runtime = _path("TRTMC_RUNTIME_ROOT", directory=True)
    native_build = _path("TRTMC_NATIVE_BUILD_DIR", directory=True)
    case = CASES[case_name]
    image = TESTS / case["test_image"]
    prompt = case["prompt"]
    processor = AutoProcessor.from_pretrained(checkpoint, use_fast=False, local_files_only=True)
    record_evidence("inputs", {"prompt": prompt, "image": image})
    with Image.open(image) as source:
        pixels = source.convert("RGB")
        for comparison in compare_inputs(
            native_build / "deepseek_vl_inputs", checkpoint, processor, pixels, prompt, tmp_path,
        ):
            _record_comparison(*comparison)
        reference_ids, reference_text = generate(checkpoint, processor, pixels, prompt, case["max_new_tokens"], "cuda")
        torch.cuda.empty_cache()
        forced = teacher_forced(checkpoint, processor, pixels, case["teacher_forced_prompt"],
                                case["teacher_forced_tokens"], "cuda") if quantized else None
    torch.cuda.empty_cache()
    command = [
        binary, "run", model_bundle, "--runtime-root", runtime, "--image", image, "--prompt", prompt,
        "--max-new-tokens", str(case["max_new_tokens"]), "--temperature", "0",
    ]
    actual = json.loads(subprocess.check_output(command, timeout=1200))
    native_ids, native_text = actual["token_ids"], actual["text"]
    reference = {"reference_text": reference_text, "reference_ids": reference_ids}
    report_native = tmp_path / "native.json"
    report_reference = tmp_path / "reference.json"
    report_native.write_text(json.dumps(actual))
    report_reference.write_text(json.dumps(reference))
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", reference)
    record_evidence("thresholds", {"expected_word": case["expected_word"]})

    if quantized:
        thresholds = json.loads((TESTS / "thresholds" / f"{case_name}.json").read_text())["threshold_overrides"]
        actual_log_probs = _engine_log_probs(model_bundle, forced)
        expected_log_probs = forced["log_probs"].cuda()
        finite = bool(torch.isfinite(actual_log_probs).all())
        kl = float((expected_log_probs.exp() * (expected_log_probs - actual_log_probs)).sum(-1).mean())
        record_evidence("teacher_forced", {"kl_mean": kl, "tokens": len(forced["tokens"]),
                                           "threshold": thresholds["teacher_forced_kl_mean"]})
        matches = {"engine_logits_finite": finite, "teacher_forced_kl": kl <= thresholds["teacher_forced_kl_mean"]}
    else:
        matches = {
            "cli_tokens": native_ids == reference_ids,
            "cli_text": native_text == reference_text,
        }
    contracts = {
        "native_expected_word": native_text.strip().casefold().removesuffix(".") == case["expected_word"],
        "reference_expected_word": reference_text.strip().casefold().removesuffix(".") == case["expected_word"],
    }
    for language in ("c", "cpp"):
        result_file = tmp_path / f"sdk-{language}.json"
        consumer = native_build / f"test_deepseek_vl_sdk_{language}"
        subprocess.run([consumer, model_bundle, runtime, image, prompt,
                        str(case["max_new_tokens"]), result_file], check=True, timeout=1800)
        sdk = json.loads(result_file.read_bytes())
        record_evidence(f"sdk_{language}", result_file)
        expected_ids, expected_text = (native_ids, native_text) if quantized else (reference_ids, reference_text)
        matches[f"sdk_{language}_tokens"] = sdk["token_ids"] == expected_ids
        matches[f"sdk_{language}_text"] = sdk["text"] == expected_text
        contracts[f"sdk_{language}_result_retained"] = sdk["result_retained_after_model_release"] is True
        if language == "cpp":
            contracts["sdk_cpp_repeat_matches"] = sdk["repeat_matches"] is True
            contracts["sdk_cpp_rejection_recovery"] = sdk["rejection_recovery"] is True
    _record_comparison(
        "Native CLI and SDK generation matches Transformers", report_native, report_reference, matches, contracts,
    )
