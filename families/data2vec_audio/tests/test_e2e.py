# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline public Task parity against Transformers on the same waveform."""

from fnmatch import fnmatchcase
import itertools
import json
import os
from pathlib import Path
import struct
import subprocess
import wave

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.bundle_writer import BUNDLE_MAGIC

from families.data2vec_audio.config import MIN_SAMPLES, VOCAB_SIZE
from tools.e2e_evidence import evidence_enabled, mark_loaded, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
FAMILY = "data2vec_audio"
MODEL_NAMES = {FAMILY, *(manifest["name"] for manifest in MANIFESTS), *CASES}


def _selection(config, option):
    return {part.strip() for raw in config.getoption(option) for part in raw.split(",") if part.strip()}


@pytest.fixture
def selected_case(request, case_name):
    models = _selection(request.config, "--e2e-model")
    if models_file := request.config.getoption("--e2e-models-file"):
        models.update(
            line.strip() for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _selection(request.config, "--e2e-testcase")
    if not models and not cases:
        pytest.skip("direct E2E requires an explicit selection")
    if models and not (models & MODEL_NAMES):
        pytest.skip("selected a different model family")
    eligible = set(CASES) if not models or FAMILY in models else {
        name for name, (manifest, _) in CASES.items() if {manifest["name"], name} & models
    }
    if cases:
        eligible &= cases
    if case_name not in eligible:
        if not eligible:
            collected = {
                item.callspec.params.get("case_name") for item in request.session.items
                if getattr(item, "callspec", None)
                and fnmatchcase(getattr(item, "originalname", "") or "", "test_*e2e")
                and item.path != Path(__file__)
            }
            if models or not (cases & collected):
                pytest.fail(f"requested E2E selection matches no {FAMILY} testcase")
        pytest.skip("selected a different testcase")
    return CASES[case_name]


def model_dir(manifest):
    from huggingface_hub import hf_hub_download

    snapshot = Path(hf_hub_download(
        manifest["hf_id"], "config.json", revision=manifest["hf_revision"], local_files_only=True,
    )).parent
    for name in ("pytorch_model.bin", "preprocessor_config.json", "vocab.json",
                 "tokenizer_config.json", "special_tokens_map.json"):
        assert (snapshot / name).is_file(), f"pinned snapshot is missing {name}"
    return snapshot


def _pcm16(audio):
    with wave.open(str(audio), "rb") as handle:
        assert (handle.getsampwidth(), handle.getnchannels(), handle.getframerate()) == (2, 1, 16000)
        pcm = handle.readframes(handle.getnframes())
        assert len(pcm) == handle.getnframes() * 2
    return pcm


def audio_for_case(case, scratch):
    audio = ROOT / case["test_input_audio"]
    if "input_samples" not in case:
        return audio
    pcm = _pcm16(audio)
    size = 2 * case["input_samples"]
    # Keep the source samples bit-identical. The maximum case adds trailing silence.
    resized = scratch / (case["name"] + ".wav")
    with wave.open(str(resized), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes(pcm[:size].ljust(size, b"\0"))
    return resized


def read_audio(audio):
    import numpy as np

    return np.frombuffer(_pcm16(audio), dtype="<i2").astype(np.float32) / 32768.0


def reference(snapshot, waveform):
    import torch
    from transformers import Data2VecAudioForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(snapshot, local_files_only=True)
    model = Data2VecAudioForCTC.from_pretrained(
        snapshot, dtype=torch.float32, local_files_only=True, attn_implementation="eager",
    ).eval()
    features = processor(waveform, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**features).logits[0]
    assert torch.isfinite(logits).all()
    predicted = logits.argmax(dim=-1).tolist()
    reference_ids = [token for token, _ in itertools.groupby(predicted) if token != model.config.pad_token_id]
    return processor.decode(predicted), reference_ids, features.input_values, logits


def _run(command, runtime_root):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH")) if value
    )
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def prepared_bundle(tmp_path_factory):
    """Build each selected manifest's bundle once."""
    bundles = {}

    def bundle_for(manifest):
        if manifest["name"] not in bundles:
            snapshot = model_dir(manifest)
            bundle = tmp_path_factory.mktemp(manifest["name"]) / manifest["bundle"]
            build(BuildRequest(
                model_dir=snapshot, output_path=bundle, family=FAMILY, task=manifest["task"],
                precision=manifest["precision"], tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            ))
            bundles[manifest["name"]] = snapshot, bundle
        return bundles[manifest["name"]]

    return bundle_for


@pytest.fixture(scope="module")
def sdk_consumer():
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    target = f"test_{FAMILY}_sdk_cpp"
    subprocess.run(["cmake", "--build", native_build, "--target", target], check=True, timeout=600)
    return native_build / target


def _record_comparison(tmp_path, label, actual, expected, expected_path):
    actual = {key: actual[key] for key in ("text", "token_ids")}
    actual_path = tmp_path / f"{label.lower()}.json"
    actual_path.write_text(json.dumps(actual), encoding="utf-8")
    checks = []
    for key, name in (("text", "Transcript"), ("token_ids", "Collapsed CTC token IDs")):
        mismatches = sum(
            value != target for value, target in itertools.zip_longest(actual[key], expected[key])
        )
        checks.append({
            "name": key + "_mismatches", "label": name + " mismatches",
            "scope": "independent_reference", "actual": mismatches,
            "operator": "==", "expected": 0, "passed": mismatches == 0,
        })
    record_evidence("reference_comparison", {
        "label": label, "scope": "independent_reference", "enforced": True,
        "native": actual_path, "reference": expected_path, "checks": checks,
    })


def _engine_logits(bundle, values):
    import tensorrt as trt
    import torch

    with bundle.open("rb") as stream:
        assert stream.read(len(BUNDLE_MAGIC)) == BUNDLE_MAGIC
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
        section = header["sections"]["model.plan"]
        stream.seek(len(BUNDLE_MAGIC) + 8 + header_size + section["offset"])
        plan = stream.read(section["length"])
    assert len(plan) == section["length"]

    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None
    audio = values.reshape(1, 1, 1, -1).float().cuda().contiguous()
    assert context.set_input_shape("audio", tuple(audio.shape))
    shape = tuple(context.get_tensor_shape("logits"))
    assert shape[1:] == (VOCAB_SIZE,)
    logits = torch.empty(shape, dtype=torch.float32, device=audio.device)
    assert context.set_tensor_address("audio", audio.data_ptr())
    assert context.set_tensor_address("logits", logits.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    return logits.cpu()


def _check_minimum_profile(tmp_path, bundle, values, expected_logits, limit=0.005):
    import numpy as np

    actual_logits = _engine_logits(bundle, values)
    assert tuple(actual_logits.shape) == tuple(expected_logits.shape)
    max_abs_error = float((actual_logits - expected_logits).abs().max())
    # Across all 32 FP32 logits, B300/TensorRT 11.4 differed by 2.9e-5.
    # Omitting the final positional convolution in the reference changed them by 1.49.
    # Cases of other precisions set their own bound (``max_logit_error``).
    if evidence_enabled():
        actual = tmp_path / "engine-logits.npy"
        expected = tmp_path / "reference-logits.npy"
        np.save(actual, actual_logits.numpy())
        np.save(expected, expected_logits.numpy())
        record_evidence("reference_comparison", {
            "label": "Minimum-profile engine logits",
            "scope": "independent_reference", "enforced": True,
            "native": actual, "reference": expected,
            "checks": [{
                "name": "max_abs_error", "label": "Maximum absolute logit error",
                "scope": "independent_reference", "actual": max_abs_error,
                "operator": "<=", "expected": limit, "passed": max_abs_error <= limit,
            }],
        })
    assert max_abs_error <= limit


def _frame_kl(actual, expected):
    """Mean over frames of KL(reference || engine) of the CTC distributions."""
    import torch

    reference = torch.log_softmax(expected.double(), -1)
    engine = torch.log_softmax(actual.double(), -1)
    return float((reference.exp() * (reference - engine)).sum(-1).mean())


def _word_error_rate(actual, expected):
    left, right = actual.split(), expected.split()
    row = list(range(len(right) + 1))
    for i, item in enumerate(left, 1):
        diagonal, row[0] = row[0], i
        for j, other in enumerate(right, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (item != other))
    return row[-1] / max(1, len(right))


def _assert_bounded(case, bundle, values, reference_text, reference_logits, native, sdk):
    """Bounds for builds that do not promise the exact fp32 CTC labels (fp16, FP8).

    The CLI and SDK transcripts agree, their word error rate against the Transformers
    transcript and the mean per-frame KL of the engine's CTC distributions against the
    Transformers logits stay under the case's bounds.
    """
    assert native["text"] == sdk["text"] and native["token_ids"] == sdk["token_ids"]
    actual_logits = _engine_logits(bundle, values)
    assert tuple(actual_logits.shape) == tuple(reference_logits.shape)
    import torch

    assert torch.isfinite(actual_logits).all()
    checks = {
        "word_error_rate": (_word_error_rate(native["text"], reference_text), case["max_word_error_rate"]),
        "frame_kl": (_frame_kl(actual_logits, reference_logits), case["max_frame_kl"]),
    }
    record_evidence("thresholds", {name: limit for name, (_, limit) in checks.items()})
    record_evidence("bounded_comparison", {name: value for name, (value, _) in checks.items()})
    print("data2vec_audio", case["name"], {name: round(value, 6) for name, (value, _) in checks.items()})
    for name, (value, limit) in checks.items():
        assert value <= limit, f"{name} {value:.6f} above {limit}"


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", CASES)
def test_e2e(tmp_path, case_name, selected_case, request):
    manifest, case = selected_case
    audio = audio_for_case(case, tmp_path)
    waveform = read_audio(audio)
    record_evidence("inputs", {"audio": audio, "sample_count": len(waveform)})
    snapshot, bundle = request.getfixturevalue("prepared_bundle")(manifest)

    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    native = _run([binary, "transcribe", bundle, "--runtime-root", runtime_root, "--input", audio], runtime_root)
    pcm = tmp_path / "input.f32"
    waveform.astype("<f4").tofile(pcm)
    consumer = request.getfixturevalue("sdk_consumer")
    sdk = _run([consumer, bundle, runtime_root, "16000", "1", pcm], runtime_root)
    mark_loaded()
    reference_text, reference_ids, values, reference_logits = reference(snapshot, waveform)
    record_evidence("native", {"text": native["text"], "token_ids": native["token_ids"], "sdk": sdk})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    exact = "max_frame_kl" not in case and "max_logit_error" not in case
    if evidence_enabled() and exact:
        expected = {"text": reference_text, "token_ids": reference_ids}
        expected_path = tmp_path / "reference.json"
        expected_path.write_text(json.dumps(expected), encoding="utf-8")
        _record_comparison(tmp_path, "CLI", native, expected, expected_path)
        _record_comparison(tmp_path, "SDK", sdk, expected, expected_path)

    if len(waveform) == MIN_SAMPLES:
        # One CTC frame can decode to blank on both sides despite a bad graph.
        _check_minimum_profile(tmp_path, bundle, values, reference_logits, case.get("max_logit_error", 0.005))
        if "max_logit_error" in case:
            assert native["token_ids"] == sdk["token_ids"]
            return
    else:
        assert reference_text and reference_ids
    if "max_frame_kl" in case:
        _assert_bounded(case, bundle, values, reference_text, reference_logits, native, sdk)
        return
    assert native["text"] == reference_text
    assert native["token_ids"] == reference_ids
    assert sdk["text"] == reference_text
    assert sdk["token_ids"] == reference_ids
