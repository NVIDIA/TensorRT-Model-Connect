# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline public Task parity against Transformers on the same waveform."""

from fnmatch import fnmatchcase
import itertools
import json
import os
from pathlib import Path
import subprocess
import wave

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, mark_loaded, record_evidence

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "manifests/data2vec-audio-base-960h.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
FAMILY = MANIFEST["family"]
MODEL_NAMES = {FAMILY, MANIFEST["name"], *CASES}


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
    eligible = set(CASES) if not models or models & {FAMILY, MANIFEST["name"]} else models & set(CASES)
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


def model_dir():
    from huggingface_hub import hf_hub_download

    snapshot = Path(hf_hub_download(
        MANIFEST["hf_id"], "config.json", revision=MANIFEST["hf_revision"], local_files_only=True,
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
    return processor.decode(predicted), reference_ids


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
    snapshot = model_dir()
    bundle = tmp_path_factory.mktemp(FAMILY) / MANIFEST["bundle"]
    build(BuildRequest(
        model_dir=snapshot, output_path=bundle, family=FAMILY, task=MANIFEST["task"],
        precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"],
    ))
    return snapshot, bundle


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


@pytest.mark.gpu
@pytest.mark.parametrize("case_name", CASES)
def test_e2e(tmp_path, case_name, selected_case, request):
    audio = audio_for_case(selected_case, tmp_path)
    waveform = read_audio(audio)
    record_evidence("inputs", {"audio": audio, "sample_count": len(waveform)})
    snapshot, bundle = request.getfixturevalue("prepared_bundle")

    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    native = _run([binary, "transcribe", bundle, "--runtime-root", runtime_root, "--input", audio], runtime_root)
    pcm = tmp_path / "input.f32"
    waveform.astype("<f4").tofile(pcm)
    consumer = request.getfixturevalue("sdk_consumer")
    sdk = _run([consumer, bundle, runtime_root, "16000", "1", pcm], runtime_root)
    mark_loaded()
    reference_text, reference_ids = reference(snapshot, waveform)
    record_evidence("native", {"text": native["text"], "token_ids": native["token_ids"], "sdk": sdk})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    if evidence_enabled():
        expected = {"text": reference_text, "token_ids": reference_ids}
        expected_path = tmp_path / "reference.json"
        expected_path.write_text(json.dumps(expected), encoding="utf-8")
        _record_comparison(tmp_path, "CLI", native, expected, expected_path)
        _record_comparison(tmp_path, "SDK", sdk, expected, expected_path)

    if selected_case.get("input_samples") != 400:
        assert reference_text and reference_ids
    assert native["text"] == reference_text
    assert native["token_ids"] == reference_ids
    assert sdk["text"] == reference_text
    assert sdk["token_ids"] == reference_ids
