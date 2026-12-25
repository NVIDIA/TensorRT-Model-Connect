# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the original checkpoint and compare every greedy continuation token.

The fp16 and FP32 bundles must give exactly the greedy tokens of the FP32 Transformers model. The FP8 bundle must give
them up to a near tie (the first differing token is within a logit tolerance of the reference's best token), keep the
expected visible text, and stay within a teacher-forced KL bound, which detects under-scaled activations.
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

from families.got_ocr2.config import CHART_MODEL_TYPE, IMAGE_TOKENS, TEXT, model_config, read_config
from families.got_ocr2.model import runtime_config
from families.got_ocr2.tests.reference import forced_log_probs, generate, prepare

ROOT = Path(__file__).resolve().parent


def _case_index(manifests):
    for key in ("name", "bundle"):
        if len({manifest[key] for manifest in manifests}) != len(manifests):
            raise ValueError(f"Duplicate GOT-OCR family manifest {key}")
    cases, owners = {}, {}
    for manifest in manifests:
        for case in manifest["testcases"]:
            name = case["name"]
            if name in cases:
                raise ValueError(f"Duplicate GOT-OCR family E2E testcase {name}")
            cases[name] = case
            owners[name] = manifest
    return cases, owners


CASES, CASE_MANIFESTS = _case_index(
    [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
)


def _names(values):
    return {item.strip() for value in values for item in str(value).split(",") if item.strip()}


def _selection_decision(models, testcases, case, collected, enabled):
    manifest = CASE_MANIFESTS[case]
    local = {manifest["family"], manifest["hf_id"], manifest["name"], case}
    if models.intersection(local) and testcases:
        matching = {
            name for name, owner in CASE_MANIFESTS.items()
            if models.intersection({owner["family"], owner["hf_id"], owner["name"], name})
        }
        if testcases - matching:
            raise ValueError("Selected GOT-OCR family model does not own a requested testcase")
    if testcases - collected:
        raise ValueError(f"Uncollected E2E case: {sorted(testcases - collected)}")
    return bool(
        (not models or models.intersection(local))
        and (not testcases or case in testcases)
        and (models or testcases or enabled)
    )


def _require_selected(request, case):
    config = request.config
    models = list(config.getoption("--e2e-model", default=[]) or [])
    testcases = _names(config.getoption("--e2e-testcase", default=[]) or [])
    models_file = config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.extend(line for line in Path(models_file).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    collected = set()
    for item in request.session.items:
        params = getattr(item, "callspec", None)
        if item.get_closest_marker("e2e") is not None and params is not None:
            collected.add(params.id)
            collected.update(value for value in params.params.values() if isinstance(value, str))
    enabled = os.environ.get("TRTMC_E2E") == "1"
    if not _selection_decision(_names(models), testcases, case, collected, enabled):
        pytest.skip("This pinned GOT-OCR 2.0 E2E case was not selected")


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
            subprocess.run([str(arg) for arg in args], check=True, stdout=stdout, stderr=stderr, timeout=900)
    finally:
        record_evidence(output.stem + "_logs", {"stdout": log, "stderr": error_log})
    return json.loads(output.read_text())


def _normalize_transcript(text):
    return " ".join(text.casefold().split())


def _visible_content(text, case):
    expected = case["reference_transcript"]
    if "\n" in expected:
        return [row.strip() for row in text.strip().splitlines()] == expected.splitlines()
    return _normalize_transcript(text) == _normalize_transcript(expected)


def _assert_tokenizer_parity(executable, tokenizer_path):
    from tokenizers import Tokenizer

    reference = Tokenizer.from_file(str(tokenizer_path))
    # Include every sampler token and exercise ordinary added tokens next to
    # text, replacement bytes, and tokens the decoder must skip.
    ids = [[index] for index in range(reference.get_vocab_size())]
    added_ids = [int(index) for index in reference.get_added_tokens_decoder()]
    ids.extend([220, 151645, index, 198] for index in added_ids)
    expected = reference.decode_batch(ids, skip_special_tokens=True)
    result = subprocess.run(
        [str(executable), str(tokenizer_path)], input=json.dumps(ids),
        capture_output=True, text=True, encoding="utf-8", check=True, timeout=60,
    )
    actual = json.loads(result.stdout)
    assert len(actual) == len(expected)
    for tokens, observed, wanted in zip(ids, actual, expected, strict=True):
        assert observed == wanted, (tokens, observed, wanted)


def _expected(checkpoint, image, manifest, case):
    import torch

    model = model_config(read_config(checkpoint / "config.json"))
    chart = model["model_type"] == CHART_MODEL_TYPE
    processor, inputs = prepare(checkpoint, image, chart=chart)
    runtime = runtime_config(checkpoint, manifest["max_sequence_length"], model=model)
    prompt = runtime["prompt_prefix_ids"] + [runtime["image_token_id"]] * IMAGE_TOKENS + runtime["prompt_suffix_ids"]
    assert inputs.input_ids.tolist() == [prompt]
    assert tuple(inputs.pixel_values.shape) == (1, 3, 1024, 1024)
    reference = generate(checkpoint, processor, inputs, case["max_new_tokens"], "cuda", chart=chart)
    assert reference["transformers_version"] == case["reference_transformers_version"]
    assert reference["precision"] == case["reference_precision"] == "fp32"
    assert 0 < len(reference["token_ids"]) <= case["max_new_tokens"]
    assert reference["token_ids"][-1] in runtime["eos_token_ids"]
    # The pinned reference splits the fixture's INVOICE into two words.
    assert _visible_content(reference["text"], case), reference["text"]
    forced = None
    if manifest.get("quantization") is not None:
        forced = (inputs.pixel_values.detach().cpu(),
                  forced_log_probs(checkpoint, inputs, reference["token_ids"], "cuda", chart=chart))
    del inputs
    gc.collect()
    torch.cuda.empty_cache()
    return reference, forced


def _record_comparison(label, native_path, reference_path, native, reference, case=None):
    agreement = int(native["token_ids"] == reference["token_ids"] and native["text"] == reference["text"])
    checks = [{"name": "exact_transcript_and_tokens", "label": "Exact transcript and token agreement",
               "scope": "independent_reference", "actual": agreement, "operator": "==", "expected": 1,
               "passed": agreement == 1}]
    if case is not None:
        visible = _visible_content(reference["text"], case)
        checks.append({"name": "visible_content", "label": "Output contains the expected visible text and values",
                       "scope": "contract", "actual": visible, "operator": "==", "expected": True, "passed": visible})
    record_evidence("reference_comparison", {
        "label": label, "scope": "independent_reference", "enforced": True,
        "native": native_path, "reference": reference_path, "checks": checks,
    })


def _read_section(bundle, name):
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        section = json.loads(built.read(header_size))["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_log_probs(bundle, pixel_values, token_ids):
    """Engine log-probabilities along ``token_ids`` (teacher forcing), one decoder step per token like the runtime."""
    import numpy as np
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    vision = runtime.deserialize_cuda_engine(_read_section(bundle, "vision.plan")).create_execution_context()
    decoder = runtime.deserialize_cuda_engine(_read_section(bundle, "decoder.plan")).create_execution_context()
    hidden = TEXT["hidden_size"]
    embedding = torch.from_numpy(np.frombuffer(_read_section(bundle, "embedding.bin"), np.float32).reshape(-1, hidden))
    layers, heads, size = TEXT["num_hidden_layers"], TEXT["num_key_value_heads"], TEXT["head_dim"]
    stream = torch.cuda.current_stream().cuda_stream
    pixels = pixel_values.to("cuda", torch.float32).contiguous()
    features = torch.empty(IMAGE_TOKENS, hidden, device="cuda")
    assert vision.set_tensor_address("pixel_values", pixels.data_ptr())
    assert vision.set_tensor_address("image_features", features.data_ptr())
    assert vision.execute_async_v3(stream)
    prompt = torch.cat([embedding[config["prompt_prefix_ids"]].cuda(), features,
                        embedding[config["prompt_suffix_ids"]].cuda()])
    past = (torch.zeros(1, device="cuda"), torch.zeros(1, device="cuda"))
    start, log_probs = 0, []
    for step in range(len(token_ids)):
        inputs = prompt if step == 0 else embedding[token_ids[step - 1]][None].cuda()
        count = inputs.shape[0]
        total = start + count
        mask = torch.zeros(count, total, device="cuda")
        mask[:, start:] = torch.triu(torch.full((count, count), -1e30, device="cuda"), 1)
        tensors = {"inputs_embeds": inputs, "position_ids": torch.arange(start, total, dtype=torch.int32, device="cuda"),
                   "attention_mask": mask, "past_key": past[0], "past_value": past[1],
                   "logits": torch.empty(1, TEXT["vocab_size"], device="cuda"),
                   "present_key": torch.empty(layers, heads, total, size, device="cuda"),
                   "present_value": torch.empty(layers, heads, total, size, device="cuda")}
        for name in ("inputs_embeds", "position_ids", "attention_mask"):
            assert decoder.set_input_shape(name, tuple(tensors[name].shape))
        for name in ("past_key", "past_value"):
            assert decoder.set_input_shape(name, (layers, heads, start, size))
        for name, tensor in tensors.items():
            assert decoder.set_tensor_address(name, tensor.data_ptr())
        assert decoder.execute_async_v3(stream)
        torch.cuda.synchronize()
        assert torch.isfinite(tensors["logits"]).all()
        log_probs.append(torch.log_softmax(tensors["logits"][0], -1).cpu())
        past, start = (tensors["present_key"], tensors["present_value"]), total
    return torch.stack(log_probs)


def _divergence_gap(native, reference, log_probs):
    """Reference log-probability gap of the first native token that differs from the reference (0 if none)."""
    for index, (token, wanted) in enumerate(zip(native, reference)):
        if token != wanted:
            return float(log_probs[index].max() - log_probs[index][token])
    return 0.0 if native == reference else float("inf")


def _check_quantized(bundle, case, native, reference, forced, native_path, reference_path):
    """Near-tie token agreement, the expected visible text, and the teacher-forced KL bound."""
    pixel_values, expected = forced
    gap = _divergence_gap(native["token_ids"], reference["token_ids"], expected)
    actual = _engine_log_probs(bundle, pixel_values, reference["token_ids"])
    kl = float((expected.exp() * (expected - actual)).sum(-1).mean())
    visible = _visible_content(native["text"], case)
    checks = [
        {"name": "near_tie", "label": "First differing token is a near tie of the reference",
         "scope": "independent_reference", "actual": gap, "operator": "<=",
         "expected": case["near_tie_logit_tolerance"], "passed": gap <= case["near_tie_logit_tolerance"]},
        {"name": "teacher_forced_kl_mean", "label": "Teacher-forced KL(Transformers FP32 || engine)",
         "scope": "independent_reference", "actual": kl, "operator": "<=",
         "expected": case["kl_mean_max"], "passed": kl <= case["kl_mean_max"]},
        {"name": "visible_content", "label": "Output contains the expected visible text and values",
         "scope": "contract", "actual": visible, "operator": "==", "expected": True, "passed": visible},
    ]
    record_evidence("reference_comparison", {"label": "CLI", "scope": "independent_reference", "enforced": True,
                                             "native": native_path, "reference": reference_path, "checks": checks})
    assert all(check["passed"] for check in checks), checks


def _cases(precision, quantization=None):
    return sorted(name for name, manifest in CASE_MANIFESTS.items()
                  if (manifest["precision"], manifest.get("quantization")) == (precision, quantization))


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp32")
@pytest.mark.parametrize("case_name", _cases("fp32"))
def test_got_ocr2_e2e(case_name, tmp_path, request):
    _run_case(case_name, tmp_path, request)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp16")
@pytest.mark.parametrize("case_name", _cases("fp16"))
def test_got_ocr2_fp16_e2e(case_name, tmp_path, request):
    """The fp16 bundle must give exactly the greedy tokens of the FP32 Transformers model."""
    _run_case(case_name, tmp_path, request)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", _cases("fp16", "fp8"))
def test_got_ocr2_fp8_e2e(case_name, tmp_path, request):
    _run_case(case_name, tmp_path, request)


def _run_case(case_name, tmp_path, request):
    _require_selected(request, case_name)
    from huggingface_hub import snapshot_download

    case = CASES[case_name]
    manifest = CASE_MANIFESTS[case_name]
    checkpoint = Path(snapshot_download(manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True))
    image = ROOT / case["test_image"]
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT", directory=True)
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR", directory=True)
    assert image.is_file()
    if model_config(read_config(checkpoint / "config.json"))["model_type"] == CHART_MODEL_TYPE:
        _assert_tokenizer_parity(native_build / "test_got_ocr2_preprocessing", checkpoint / "tokenizer.json")
    record_evidence("inputs", {"image": image, "prompt": case["prompt"]})
    record_evidence("checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]})
    with evidence_stage("official_transformers"):
        reference, forced = _expected(checkpoint, image, manifest, case)
        record_evidence("reference", reference)
        reference_path = tmp_path / "reference.json"
        reference_path.write_text(json.dumps(reference))
    with evidence_stage("public_bundle_build"):
        bundle = tmp_path / manifest["bundle"]
        build(BuildRequest(model_dir=checkpoint, output_path=bundle, family=manifest["family"],
                           task=manifest["task"], precision=manifest["precision"],
                           max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    with evidence_stage("native_cli_and_sdk"):
        native_path = tmp_path / "cli-output.json"
        native = _run_json([binary, "run", bundle, "--runtime-root", runtime_root, "--image", image,
                            "--prompt", case["prompt"], "--max-new-tokens", case["max_new_tokens"]], native_path)
        record_evidence("native", native)
        if forced is None:
            assert native["token_ids"] == reference["token_ids"]
            assert native["text"] == reference["text"]
            _record_comparison("CLI", native_path, reference_path, native, reference, case)
        else:
            _check_quantized(bundle, case, native, reference, forced, native_path, reference_path)
        # The SDKs must match the reference exactly, or the CLI output for a quantized bundle.
        wanted = reference if forced is None else native
        for api in ("c", "cpp"):
            executable = native_build / f"test_got_ocr2_sdk_{api}"
            assert executable.is_file()
            output = tmp_path / f"sdk-{api}-output.json"
            actual = _run_json([executable, bundle, runtime_root, image, case["max_new_tokens"], output],
                               output, separate_output=True)
            record_evidence(f"sdk_{api}", actual)
            assert actual["token_ids"] == wanted["token_ids"]
            assert actual["text"] == wanted["text"]
            if forced is None:
                _record_comparison(f"SDK {api}", output, reference_path, actual, reference)
            assert actual["result_retained_after_model_release"] is True
            if api == "cpp":
                assert actual["repeat_matches"] is True and actual["rejection_recovery"] is True
