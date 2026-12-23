# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Conformer checkpoint -> TensorRT bundle -> native Task -> exact CTC labels and text."""

import json
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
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
        if model_filters and not model_filters.intersection({"wav2vec2_conformer", manifest["name"], name}):
            continue
        if case_filters and case["name"] not in case_filters:
            continue
        marks = [] if enabled else [pytest.mark.skip(reason="select Wav2Vec2 Conformer E2E explicitly")]
        parameters.append(pytest.param(case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    path = os.environ.get("TRTMC_WAV2VEC2_CONFORMER_MODEL_DIR")
    if path:
        return Path(path)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=manifest["hf_id"], revision=manifest["hf_revision"],
                                  local_files_only=True))


def _audio():
    import soundfile as sf

    samples, rate = sf.read(ROOT / "data/speech.flac", dtype="float32")
    assert rate == 16000 and samples.ndim == 1
    assert len(samples) == 249734
    return [samples, samples[:len(samples) // 2], samples]



def _reference(model_dir, audio, limit):
    import torch
    from transformers import AutoFeatureExtractor, AutoTokenizer, Wav2Vec2ConformerForCTC

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = AutoFeatureExtractor.from_pretrained(model_dir, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    model = Wav2Vec2ConformerForCTC.from_pretrained(
        model_dir, dtype=torch.float32, trust_remote_code=False,
    ).cuda().eval()
    expected, logits = [], []
    for index, samples in enumerate(audio):
        inputs = processor(samples, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            output = model(**inputs).logits[0]
        logits.append(output.double().cpu().numpy())
        labels = output.argmax(-1).tolist()
        ids, previous = [], -1
        for label in labels:
            if label != previous and label != model.config.pad_token_id:
                ids.append(label)
            previous = label
        ids = ids[:5 if index == 3 else limit]
        expected.append({"token_ids": ids, "text": tokenizer.decode(ids, group_tokens=False,
            skip_special_tokens=False, clean_up_tokenization_spaces=False)})
    return expected, logits


def _bundle_plan(bundle):
    data = Path(bundle).read_bytes()
    (header_length,) = struct.unpack("<Q", data[8:16])
    header = json.loads(data[16:16 + header_length])
    item = header["sections"]["model.plan"]
    start = 16 + header_length + item["offset"]
    return data[start:start + item["length"]]


def _engine_logits(bundle, samples):
    """Run the bundle's engine from Python on the raw waveform."""
    import tensorrt as trt
    import torch

    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(_bundle_plan(bundle))
    context = engine.create_execution_context()
    audio = torch.from_numpy(samples).cuda()
    assert context.set_input_shape("input_values", tuple(audio.shape))
    logits = torch.empty(tuple(context.get_tensor_shape("logits")), device="cuda")
    context.set_tensor_address("input_values", audio.data_ptr())
    context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return logits.double().cpu().numpy()


def _frame_kl(actual, expected):
    """Mean over frames of KL(reference || engine) of the CTC distributions."""
    reference = expected - np.logaddexp.reduce(expected, -1, keepdims=True)
    engine = actual - np.logaddexp.reduce(actual, -1, keepdims=True)
    return float((np.exp(reference) * (reference - engine)).sum(-1).mean())


def _word_error_rate(actual, expected):
    left, right = actual.split(), expected.split()
    row = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        diagonal, row[0] = row[0], i
        for j, other in enumerate(right, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (item != other))
    return row[-1] / len(right)


def _assert_bounded(case, bundle, audio, actual, expected, logits):
    """Bounds for builds that do not promise the exact fp32 CTC labels (fp16).

    The word error rate of the full waveform against the Transformers transcript and
    the mean per-frame KL of the engine's CTC distributions against the Transformers
    logits on the full and the half waveform stay under the case's bounds. The half
    waveform ends inside a word, so only its KL is bounded.
    """
    rate = _word_error_rate(actual[0]["text"], expected[0]["text"])
    checks = {"word_error_rate": (rate, case["max_word_error_rate"])}
    for index in (0, 1):
        divergence = _frame_kl(_engine_logits(bundle, audio[index]), logits[index])
        checks[f"frame_kl_{index}"] = (divergence, case["max_frame_kl"])
    record_evidence("thresholds", {name: limit for name, (_, limit) in checks.items()})
    record_evidence("bounded_comparison", {name: value for name, (value, _) in checks.items()})
    print("wav2vec2_conformer", {name: round(value, 6) for name, (value, _) in checks.items()})
    for name, (value, limit) in checks.items():
        assert value <= limit, f"{name} {value:.6f} above {limit}"


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    from families.wav2vec2_conformer.tests.math_check import check_math

    assert case["reference_precision"] == "fp32"
    model_dir = _checkpoint(manifest)
    check_math(manifest["precision"])
    assert resolve_family(load_model_metadata(model_dir))[0] == "wav2vec2_conformer"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "wav2vec2_conformer_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    consumer = native_build / "wav2vec2_conformer_e2e"
    assert consumer.is_file()
    audio = _audio()
    audio.append(audio[0])
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence("checkpoint", {"model_dir": str(model_dir), "hf_id": manifest["hf_id"],
                                    "hf_revision": manifest["hf_revision"]})
    with evidence_stage("reference"):
        expected, logits = _reference(model_dir, audio, case["max_output_tokens"])
    assert expected[0]["token_ids"] != expected[1]["token_ids"], "reference must respond to its audio"
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(model_dir, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], max_sequence_length=manifest["max_sequence_length"],
                           tensor_parallel_size=manifest["tensor_parallel_size"],
                           quantization=manifest.get("quantization")))
    requests = []
    for index, samples in enumerate(audio):
        path = tmp_path / f"audio-{index}.f32"
        samples.tofile(path)
        requests.append({"audio": str(path), "max_output_tokens": 5 if index == 3 else case["max_output_tokens"]})
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(consumer), str(bundle), str(runtime), str(path)]
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=600)
        record_evidence("commands", {"argv": command})
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert len(actual) == len(expected)
        assert actual[0] == actual[2]
        for reference in expected:
            assert reference["token_ids"] and reference["text"].strip()
        if "max_frame_kl" in case:
            _assert_bounded(case, bundle, audio, actual, expected, logits)
            return
        for native, reference in zip(actual, expected):
            assert native == reference
