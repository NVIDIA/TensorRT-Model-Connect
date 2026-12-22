# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native SEW-D task against the pinned Transformers model."""

import json
from fnmatch import fnmatchcase
import os
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "sew_d"
ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _filters(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in value.split(",")
        if item.strip()
    }


def _select(request, case_name):
    manifest = CASES[case_name][0]
    models = _filters(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line
            for line in map(str.strip, Path(models_file).read_text(encoding="utf-8").splitlines())
            if line and not line.startswith("#")
        )
    testcases = _filters(request.config, "--e2e-testcase")
    if not models and not testcases:
        pytest.skip("select an E2E model or testcase explicitly")
    if models and not models.intersection({FAMILY, manifest["name"], case_name}):
        pytest.skip("another family was selected")
    if testcases and case_name not in testcases:
        if models:
            pytest.fail(f"{FAMILY} does not own any selected testcase: {sorted(testcases)}")
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec")
            and fnmatchcase(getattr(item, "originalname", item.name), "test_*e2e")
        }
        if not testcases.intersection(collected):
            pytest.fail(f"selected testcases were not collected: {sorted(testcases)}")
        pytest.skip("another testcase was selected")


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )


def _native(bundle, audio):
    binary = Path(os.environ["TRTMC_BINARY"]).resolve(strict=True)
    root = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve(strict=True)
    completed = subprocess.run(
        [
            str(binary),
            "transcribe",
            str(bundle),
            "--runtime-root",
            str(root),
            "--input",
            str(audio),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    payloads = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(payloads) == 1, completed.stdout
    return payloads[0]


def _input_values(model_dir, audio):
    from transformers import AutoProcessor

    with wave.open(str(audio)) as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    waveform = samples.astype(np.float32) / 32768
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    return processor, processor(waveform, sampling_rate=rate, return_tensors="pt").input_values


def official_reference(model_dir, audio):
    import torch
    from transformers import SEWDForCTC

    processor, values = _input_values(model_dir, audio)
    model = SEWDForCTC.from_pretrained(model_dir, local_files_only=True).eval()
    with torch.inference_mode():
        logits = model(values).logits[0].double()
    predicted = logits.argmax(-1).tolist()

    blank = model.config.pad_token_id
    collapsed = [
        token
        for index, token in enumerate(predicted)
        if token != blank and (index == 0 or token != predicted[index - 1])
    ]
    return processor.decode(predicted), collapsed, logits.numpy()


def _bundle_plan(bundle):
    data = Path(bundle).read_bytes()
    (header_length,) = struct.unpack("<Q", data[8:16])
    header = json.loads(data[16 : 16 + header_length])
    item = header["sections"]["model.plan"]
    start = 16 + header_length + item["offset"]
    return data[start : start + item["length"]]


def engine_logits(bundle, model_dir, audio):
    """Run the bundle's engine from Python on the Transformers input values."""
    import tensorrt as trt
    import torch

    _, values = _input_values(model_dir, audio)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(_bundle_plan(bundle))
    context = engine.create_execution_context()
    audio_values = values.reshape(1, 1, 1, -1).float().contiguous().cuda()
    context.set_input_shape("audio", tuple(audio_values.shape))
    logits = torch.empty(tuple(context.get_tensor_shape("logits")), device="cuda")
    context.set_tensor_address("audio", audio_values.data_ptr())
    context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.current_stream()
    context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return logits.double().cpu().numpy()


def frame_kl(actual, expected):
    """Mean over frames of KL(reference || engine) of the CTC distributions."""
    reference = expected - np.logaddexp.reduce(expected, -1, keepdims=True)
    engine = actual - np.logaddexp.reduce(actual, -1, keepdims=True)
    return float((np.exp(reference) * (reference - engine)).sum(-1).mean())


def _edit_distance(left, right):
    row = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        diagonal, row[0] = row[0], i
        for j, other in enumerate(right, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (item != other))
    return row[-1]


def _record_comparison(tmp_path, native, reference):
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    scope = "independent_reference"
    checks = []
    for name, label in (("transcript", "Exact transcript"), ("token_ids", "Exact CTC IDs")):
        equal = native[name] == reference[name]
        checks.append(
            {
                "name": name,
                "label": label,
                "scope": scope,
                "actual": int(equal),
                "operator": "==",
                "expected": 1,
                "passed": equal,
            }
        )
    record_evidence(
        "reference_comparison",
        {
            "label": "Unpadded waveform transcription",
            "scope": scope,
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )


def _assert_bounded(tmp_path, bundle, checkpoint, audio, case, native, reference):
    """Bounds for builds that do not promise the exact fp32 transcript (fp16, FP8).

    The word error rate against the Transformers transcript and the mean per-frame KL of
    the engine's CTC distributions against the Transformers logits stay under the case's
    bounds. The KL catches FP8 builds with too small activation scales whose transcript
    of this clip changes by one word or none.
    """
    reference_text, reference_logits = reference
    words = reference_text.split()
    rate = _edit_distance(native["text"].split(), words) / len(words)
    logits = engine_logits(bundle, checkpoint, audio)
    assert logits.shape == reference_logits.shape and np.isfinite(logits).all()
    kl = frame_kl(logits, reference_logits)
    checks = []
    for name, actual, limit in (
        ("word_error_rate", rate, case["max_word_error_rate"]),
        ("frame_kl", kl, case["max_frame_kl"]),
    ):
        checks.append(
            {
                "name": name,
                "label": name.replace("_", " "),
                "scope": "independent_reference",
                "actual": actual,
                "operator": "<=",
                "expected": limit,
                "passed": actual <= limit,
            }
        )
    native_path = tmp_path / "native.json"
    native_path.write_text(json.dumps({"transcript": native["text"]}), encoding="utf-8")
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps({"transcript": reference_text}), encoding="utf-8")
    record_evidence("thresholds", {check["name"]: check["expected"] for check in checks})
    record_evidence(
        "reference_comparison",
        {
            "label": "Unpadded waveform transcription (bounded)",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    print(f"sew_d word error rate {rate:.4f}, frame KL {kl:.5f}: {native['text']!r}")
    assert rate <= case["max_word_error_rate"], f"word error rate {rate:.4f}"
    assert kl <= case["max_frame_kl"], f"frame KL {kl:.5f}"


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_e2e(request, tmp_path, case_name):
    _select(request, case_name)
    manifest, case = CASES[case_name]
    checkpoint = _checkpoint(manifest)
    audio = ROOT / case["test_input_audio"]
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
        )
    )
    native = _native(bundle, audio)
    reference_text, reference_ids, reference_logits = official_reference(checkpoint, audio)
    native_text, native_ids = native["text"], native["token_ids"]
    record_evidence("inputs", {"audio": audio})
    record_evidence("native", {"transcript": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    assert reference_text and reference_ids
    if "max_frame_kl" in case:
        reference = (reference_text, reference_logits)
        _assert_bounded(tmp_path, bundle, checkpoint, audio, case, native, reference)
        return
    _record_comparison(
        tmp_path,
        {"transcript": native_text, "token_ids": native_ids},
        {"transcript": reference_text, "token_ids": reference_ids},
    )
    assert reference_text and reference_ids
    assert native_text == reference_text
    assert native_ids == reference_ids
