# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline public Task parity against Transformers on the same waveform."""

import itertools
import json
import os
from pathlib import Path
import subprocess
import wave

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import mark_loaded, record_evidence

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
                if getattr(item, "callspec", None) and item.name.startswith("test_e2e")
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


def read_audio(audio):
    import numpy as np

    with wave.open(str(audio), "rb") as handle:
        assert (handle.getsampwidth(), handle.getnchannels(), handle.getframerate()) == (2, 1, 16000)
        pcm = handle.readframes(handle.getnframes())
        assert len(pcm) == handle.getnframes() * 2
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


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


@pytest.mark.gpu
@pytest.mark.parametrize("case_name", CASES)
def test_e2e(tmp_path, case_name, selected_case):
    audio = ROOT / selected_case["test_input_audio"]
    waveform = read_audio(audio)
    snapshot = model_dir()
    bundle = tmp_path / MANIFEST["bundle"]
    build(BuildRequest(
        model_dir=snapshot, output_path=bundle, family=FAMILY, task=MANIFEST["task"],
        precision=MANIFEST["precision"], tensor_parallel_size=MANIFEST["tensor_parallel_size"],
    ))

    runtime_root = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ["TRTMC_BINARY"])
    native = _run([binary, "transcribe", bundle, "--runtime-root", runtime_root, "--input", audio], runtime_root)
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    target = f"test_{FAMILY}_sdk_cpp"
    subprocess.run(["cmake", "--build", native_build, "--target", target], check=True, timeout=600)
    pcm = tmp_path / "input.f32"
    waveform.astype("<f4").tofile(pcm)
    sdk = _run([native_build / target, bundle, runtime_root, "16000", "1", pcm], runtime_root)
    mark_loaded()
    reference_text, reference_ids = reference(snapshot, waveform)
    native_text = native["text"]
    native_ids = native["token_ids"]
    record_evidence("inputs", {"audio": audio})
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})

    assert reference_text and reference_ids
    assert native_text == reference_text
    assert native_ids == reference_ids
    assert sdk["text"] == reference_text
    assert sdk["token_ids"] == reference_ids
