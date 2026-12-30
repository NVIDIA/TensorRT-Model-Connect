# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the original checkpoint and compare every greedy continuation token.

Unquantized cases must match the Transformers FP32 tokens exactly. FP8 cases
must give the expected answer and stay within ``teacher_forced_kl_mean``
(``thresholds/<case>.json``): the KL of the bundle's engines to Transformers
FP32 along a teacher-forced greedy continuation of the same image.
"""

import gc
import json
import os
import struct
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

from families.deepseek_vl_hybrid.checkpoint import (
    HEAD_DIM,
    HEADS,
    HIDDEN,
    IMAGE_TOKENS,
    LAYERS,
    VOCAB,
)
from families.deepseek_vl_hybrid.config import BOS, IMAGE_TOKEN_ID, PROMPT_PREFIX, PROMPT_SUFFIX
from families.deepseek_vl_hybrid.tests.reference import generate, prepare, teacher_forced

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifests/deepseek-vl-7b-chat.json").read_text())
FP8_MANIFEST = json.loads((ROOT / "manifests/deepseek-vl-7b-chat-fp8.json").read_text())
MANIFEST_OF = {
    case["name"]: manifest
    for manifest in (MANIFEST, FP8_MANIFEST)
    for case in manifest["testcases"]
}
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
FP8_CASES = {case["name"]: case for case in FP8_MANIFEST["testcases"]}


def _names(values):
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _local_names(case):
    return {MANIFEST["family"], MANIFEST["hf_id"], MANIFEST_OF[case]["name"], case}


def _selection_decision(models, testcases, case, collected, enabled):
    local = _local_names(case)
    selected_cases = {name for name in MANIFEST_OF if models & _local_names(name)}
    if selected_cases and testcases and selected_cases.isdisjoint(testcases):
        raise ValueError("DeepSeek-VL Hybrid model and testcase filters select no common case")
    if testcases - collected:
        raise ValueError(f"Uncollected E2E case: {sorted(testcases - collected)}")
    return bool(
        (not models or models.intersection(local))
        and (not testcases or case in testcases)
        and (models or testcases or enabled)
    )


def test_explicit_hybrid_selection_rejects_mismatched_case():
    case = "deepseek-vl-7b-chat-ocr"
    foreign = "other-family-case"
    for model in ("deepseek_vl_hybrid", case):
        with pytest.raises(ValueError, match="select no common case"):
            _selection_decision({model}, {foreign}, case, {case, foreign}, False)
    assert not _selection_decision({"other-family"}, {foreign}, case, {case, foreign}, False)


def _require_selected(request, case):
    config = request.config
    models = list(config.getoption("--e2e-model", default=[]) or [])
    testcases = _names(config.getoption("--e2e-testcase", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.extend(
            line
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    collected = set()
    for item in request.session.items:
        params = getattr(item, "callspec", None)
        if item.get_closest_marker("e2e") is not None and params is not None:
            collected.add(params.id)
            collected.update(value for value in params.params.values() if isinstance(value, str))
    enabled = os.environ.get("TRTMC_E2E") == "1"
    if not _selection_decision(_names(models), testcases, case, collected, enabled):
        pytest.skip("This pinned DeepSeek-VL Hybrid E2E case was not selected")


def _required_path(variable, *, directory=False):
    value = os.environ.get(variable)
    assert value, f"Selected E2E requires {variable}"
    path = Path(value).resolve()
    assert path.is_dir() if directory else path.is_file(), path
    return path


def _run_json(args, output, *, separate_output=False):
    log = output.with_suffix(".stdout.log") if separate_output else output
    error_log = output.with_suffix(".stderr.log")
    try:
        with log.open("w") as stdout, error_log.open("w") as stderr:
            subprocess.run(
                [str(arg) for arg in args], check=True, stdout=stdout, stderr=stderr, timeout=1800
            )
    finally:
        record_evidence(output.stem + "_logs", {"stdout": log, "stderr": error_log})
    return json.loads(output.read_text())


def _check_tokenizer(checkpoint, native_build, question):
    from tokenizers import Tokenizer

    executable = native_build / "test_deepseek_vl_hybrid_tokenizer_probe"
    assert executable.is_file()
    tokenizer_path = checkpoint / "tokenizer.json"
    prompts = (
        PROMPT_PREFIX,
        question + PROMPT_SUFFIX,
        "mørk café øöú",
        "漢字 中文 ১২²",
        "   1",
        "word  ",
        "a\r\nb \n",
        "x\vHello",
        "y\u0085z\u2028 ",
        "it's\u3000 ",
        "ø" * 1400,
        "öø" * 350 + " hello",
    )
    sequences = [[token] for token in range(VOCAB)]
    sequences.extend(
        [[100000, 100002, 102399, 100001], [3032, 95, 4416], [100015, 76, 100002, 29380]]
    )
    inputs = "".join(json.dumps(value) + "\n" for value in (*prompts, *sequences))
    output = subprocess.run(
        [executable, tokenizer_path],
        input=inputs,
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    reference = Tokenizer.from_file(str(tokenizer_path))
    native = [json.loads(row) for row in output.stdout.rstrip("\n").split("\n")]
    assert len(native) == len(prompts) + len(sequences)
    for prompt, actual in zip(prompts, native[: len(prompts)], strict=True):
        ids = reference.encode(prompt, add_special_tokens=False).ids
        assert actual == {"ids": ids, "text": reference.decode(ids)}
    assert native[len(prompts) :] == reference.decode_batch(sequences, skip_special_tokens=True)
    return [BOS, *native[0]["ids"], *([IMAGE_TOKEN_ID] * IMAGE_TOKENS), *native[1]["ids"]]


def _normalize_transcript(text):
    return " ".join(text.casefold().split()).removesuffix(".")


def _check_pixels(native_build, image, tmp_path, inputs):
    import numpy as np

    executable = native_build / "test_deepseek_vl_hybrid_image_probe"
    assert executable.is_file()
    output = tmp_path / "native-pixels.bin"
    subprocess.run([executable, image, output], check=True, timeout=60)
    pixels = np.fromfile(output, dtype=np.float32)
    high = inputs.high_res_pixel_values.numpy().ravel()
    low = inputs.pixel_values.numpy().ravel()
    assert pixels.size == high.size + low.size
    np.testing.assert_allclose(pixels[: high.size], high, rtol=0, atol=1e-6)
    np.testing.assert_allclose(pixels[high.size :], low, rtol=0, atol=1e-6)


def _expected(checkpoint, image, case, native_prompt, native_build, tmp_path):
    import torch

    processor, inputs = prepare(checkpoint, image, case["prompt"])
    assert inputs.input_ids.tolist() == [native_prompt]
    assert tuple(inputs.pixel_values.shape) == (1, 3, 384, 384)
    assert tuple(inputs.high_res_pixel_values.shape) == (1, 3, 1024, 1024)
    _check_pixels(native_build, image, tmp_path, inputs)
    reference = generate(checkpoint, processor, inputs, case["max_new_tokens"], "cuda")
    assert 0 < len(reference["token_ids"]) <= case["max_new_tokens"]
    assert _normalize_transcript(reference["text"]) == _normalize_transcript(case["expected_text"])
    del inputs
    gc.collect()
    torch.cuda.empty_cache()
    return reference


def _record_comparison(label, native_path, reference_path, native, reference, case=None):
    agreement = int(
        native["token_ids"] == reference["token_ids"] and native["text"] == reference["text"]
    )
    checks = [
        {
            "name": "exact_transcript_and_tokens",
            "label": "Exact text and token agreement",
            "scope": "independent_reference",
            "actual": agreement,
            "operator": "==",
            "expected": 1,
            "passed": agreement == 1,
        }
    ]
    if case is not None:
        visible = _normalize_transcript(reference["text"]) == _normalize_transcript(
            case["expected_text"]
        )
        checks.append(
            {
                "name": "manifest_transcript",
                "label": "Output matches the visible image content",
                "scope": "contract",
                "actual": visible,
                "operator": "==",
                "expected": True,
                "passed": visible,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_deepseek_vl_hybrid_e2e(case_name, tmp_path, tmp_path_factory, request):
    _require_selected(request, case_name)
    from huggingface_hub import snapshot_download

    case = CASES[case_name]
    checkpoint = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    image = ROOT / case["test_image"]
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT", directory=True)
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR", directory=True)
    assert image.is_file()
    record_evidence("inputs", {"image": image, "prompt": case["prompt"]})
    record_evidence(
        "checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]}
    )
    with evidence_stage("native_tokenizer"):
        native_prompt = _check_tokenizer(checkpoint, native_build, case["prompt"])
    with evidence_stage("official_transformers"):
        reference = _expected(checkpoint, image, case, native_prompt, native_build, tmp_path)
        record_evidence("reference", reference)
        reference_path = tmp_path / "reference.json"
        reference_path.write_text(json.dumps(reference))
    with evidence_stage("public_bundle_build"):
        bundle = tmp_path_factory.getbasetemp() / MANIFEST["bundle"]
        if not bundle.is_file():
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=bundle,
                    family=MANIFEST["family"],
                    task=MANIFEST["task"],
                    precision=MANIFEST["precision"],
                    max_sequence_length=MANIFEST["max_sequence_length"],
                    tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                )
            )
    with evidence_stage("native_cli_and_sdk"):
        native_path = tmp_path / "cli-output.json"
        native = _run_json(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime_root,
                "--image",
                image,
                "--prompt",
                case["prompt"],
                "--max-new-tokens",
                case["max_new_tokens"],
            ],
            native_path,
        )
        record_evidence("native", native)
        _record_comparison("CLI", native_path, reference_path, native, reference, case)
        assert native["token_ids"] == reference["token_ids"]
        assert native["text"] == reference["text"]
        for api in ("c", "cpp"):
            executable = native_build / f"test_deepseek_vl_hybrid_sdk_{api}"
            assert executable.is_file()
            output = tmp_path / f"sdk-{api}-output.json"
            actual = _run_json(
                [
                    executable,
                    bundle,
                    runtime_root,
                    image,
                    case["max_new_tokens"],
                    case["prompt"],
                    output,
                ],
                output,
                separate_output=True,
            )
            record_evidence(f"sdk_{api}", actual)
            _record_comparison(f"SDK {api}", output, reference_path, actual, reference)
            assert actual["token_ids"] == reference["token_ids"]
            assert actual["text"] == reference["text"]
            assert actual["result_retained_after_model_release"] is True
            if api == "cpp":
                assert actual["repeat_matches"] is True and actual["rejection_recovery"] is True


def _read_section(bundle, name):
    with bundle.open("rb") as source:
        assert source.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_size))
        section = header["sections"][name]
        source.seek(16 + header_size + section["offset"])
        return source.read(section["length"])


def _engine_log_probs(bundle, forced):
    """Log-probabilities of the bundle's engines along ``forced``, run like the native pipeline.

    The vision engine encodes both resolutions, its rows replace the image
    tokens of the prompt, the decoder prefills the prompt in one call and then
    takes the forced tokens one at a time with the returned K/V as the next past.
    """
    import numpy as np
    import tensorrt as trt
    import torch

    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engines = {
        name: runtime.deserialize_cuda_engine(_read_section(bundle, name))
        for name in ("vision.plan", "decoder.plan")
    }
    contexts = {name: engine.create_execution_context() for name, engine in engines.items()}
    table = np.frombuffer(_read_section(bundle, "embedding.bin"), dtype="<f4").reshape(-1, HIDDEN)
    table = torch.from_numpy(table.copy()).cuda()
    # An empty past (prefill) still needs a valid address, like the native pipeline's.
    placeholder = torch.zeros(1, device="cuda")

    def run(name, inputs):
        engine, context = engines[name], contexts[name]
        for key, tensor in inputs.items():
            context.set_input_shape(key, tuple(tensor.shape))
            address = tensor.data_ptr() if tensor.numel() else placeholder.data_ptr()
            context.set_tensor_address(key, address)
        outputs = {}
        for index in range(engine.num_io_tensors):
            key = engine.get_tensor_name(index)
            if engine.get_tensor_mode(key) == trt.TensorIOMode.OUTPUT:
                shape = tuple(context.get_tensor_shape(key))
                outputs[key] = torch.empty(shape, device="cuda")
                context.set_tensor_address(key, outputs[key].data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return outputs

    ids = torch.tensor(forced["prompt_ids"], device="cuda")
    pixels = {
        "pixel_values": forced["pixel_values"].cuda(),
        "high_res_pixel_values": forced["high_res_pixel_values"].cuda(),
    }
    embeddings = table[ids].clone()
    embeddings[ids == IMAGE_TOKEN_ID] = run("vision.plan", pixels)["image_features"]
    keys = torch.zeros(LAYERS, HEADS, 0, HEAD_DIM, device="cuda")
    values, length, log_probs = keys.clone(), 0, []
    steps = [embeddings] + [table[token : token + 1] for token in forced["tokens"][:-1]]
    for rows in steps:
        count = rows.shape[0]
        mask = torch.zeros(count, length + count, device="cuda")
        mask[:, length:] = torch.triu(torch.full((count, count), -1.0e30, device="cuda"), 1)
        outputs = run(
            "decoder.plan",
            {
                "inputs_embeds": rows.contiguous(),
                "position_ids": torch.arange(
                    length, length + count, dtype=torch.int32, device="cuda"
                ),
                "attention_mask": mask,
                "past_key": keys,
                "past_value": values,
            },
        )
        keys, values = outputs["present_key"], outputs["present_value"]
        length += count
        log_probs.append(torch.log_softmax(outputs["logits"].reshape(-1), -1))
    return torch.stack(log_probs)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", sorted(FP8_CASES))
def test_deepseek_vl_hybrid_fp8_e2e(case_name, tmp_path, tmp_path_factory, request):
    _require_selected(request, case_name)
    import torch
    from huggingface_hub import snapshot_download

    case = FP8_CASES[case_name]
    checkpoint = Path(
        snapshot_download(
            FP8_MANIFEST["hf_id"], revision=FP8_MANIFEST["hf_revision"], local_files_only=True
        )
    )
    image = ROOT / case["test_image"]
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT", directory=True)
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR", directory=True)
    assert image.is_file()
    threshold = json.loads((ROOT / "thresholds" / f"{case_name}.json").read_text())[
        "threshold_overrides"
    ]["teacher_forced_kl_mean"]
    record_evidence("inputs", {"image": image, "prompt": case["prompt"]})
    record_evidence(
        "checkpoint",
        {"hf_id": FP8_MANIFEST["hf_id"], "hf_revision": FP8_MANIFEST["hf_revision"]},
    )
    with evidence_stage("official_transformers"):
        processor, inputs = prepare(checkpoint, image, case["teacher_forced_prompt"])
        forced = teacher_forced(
            checkpoint, processor, inputs, case["teacher_forced_tokens"], "cuda"
        )
        record_evidence(
            "reference",
            {"teacher_forced_tokens": forced["tokens"], "expected_text": case["expected_text"]},
        )
        del inputs
        gc.collect()
        torch.cuda.empty_cache()
    with evidence_stage("public_bundle_build"):
        bundle = tmp_path_factory.getbasetemp() / FP8_MANIFEST["bundle"]
        if not bundle.is_file():
            build(
                BuildRequest(
                    model_dir=checkpoint,
                    output_path=bundle,
                    family=FP8_MANIFEST["family"],
                    task=FP8_MANIFEST["task"],
                    precision=FP8_MANIFEST["precision"],
                    quantization=FP8_MANIFEST["quantization"],
                    max_sequence_length=FP8_MANIFEST["max_sequence_length"],
                    tensor_parallel_size=FP8_MANIFEST["tensor_parallel_size"],
                )
            )
    with evidence_stage("native_cli_and_sdk"):
        native_path = tmp_path / "cli-output.json"
        native = _run_json(
            [
                binary,
                "run",
                bundle,
                "--runtime-root",
                runtime_root,
                "--image",
                image,
                "--prompt",
                case["prompt"],
                "--max-new-tokens",
                case["max_new_tokens"],
            ],
            native_path,
        )
        record_evidence("native", native)
        sdk = {}
        for api in ("c", "cpp"):
            executable = native_build / f"test_deepseek_vl_hybrid_sdk_{api}"
            assert executable.is_file()
            output = tmp_path / f"sdk-{api}-output.json"
            sdk[api] = _run_json(
                [
                    executable,
                    bundle,
                    runtime_root,
                    image,
                    case["max_new_tokens"],
                    case["prompt"],
                    output,
                ],
                output,
                separate_output=True,
            )
            record_evidence(f"sdk_{api}", sdk[api])
    with evidence_stage("teacher_forced"):
        actual = _engine_log_probs(bundle, forced)
        expected = forced["log_probs"].cuda()
        finite = bool(torch.isfinite(actual).all())
        kl = float((expected.exp() * (expected - actual)).sum(-1).mean())
        record_evidence(
            "teacher_forced",
            {"kl_mean": kl, "tokens": len(forced["tokens"]), "threshold": threshold},
        )
    answer = _normalize_transcript(native["text"]) == _normalize_transcript(case["expected_text"])
    checks = [
        {
            "name": "native_answer",
            "label": "Native answer matches the visible image content",
            "scope": "contract",
            "actual": native["text"],
            "operator": "==",
            "expected": case["expected_text"],
            "passed": answer,
        },
        {
            "name": "engine_logits_finite",
            "label": "Every teacher-forced logit is finite",
            "scope": "independent_reference",
            "actual": finite,
            "operator": "==",
            "expected": True,
            "passed": finite,
        },
        {
            "name": "teacher_forced_kl_mean",
            "label": "Mean KL of the FP8 engines to Transformers FP32",
            "scope": "independent_reference",
            "actual": kl,
            "operator": "<=",
            "expected": threshold,
            "passed": kl <= threshold,
        },
    ]
    for api, result in sdk.items():
        same = result["token_ids"] == native["token_ids"] and result["text"] == native["text"]
        checks.append(
            {
                "name": f"sdk_{api}_matches_cli",
                "label": f"SDK {api} tokens and text match the CLI",
                "scope": "contract",
                "actual": same,
                "operator": "==",
                "expected": True,
                "passed": same and result["result_retained_after_model_release"] is True,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "FP8 answer and teacher-forced description against the FP32 model",
            "scope": "independent_reference",
            "enforced": True,
            "checks": checks,
        },
    )
    print(
        f"deepseek_vl_hybrid {case_name}: answer {native['text']!r}, teacher-forced KL {kl:.5f} "
        f"over {len(forced['tokens'])} tokens (threshold {threshold})"
    )
    failed = [check for check in checks if not check["passed"]]
    assert not failed, failed
