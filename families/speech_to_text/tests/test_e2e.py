# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native Speech2Text task against the pinned Transformers model."""

import json
from fnmatch import fnmatchcase
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "speech_to_text"
ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads(
    (ROOT / "manifests" / "s2t-small-librispeech-asr.json").read_text(encoding="utf-8")
)
CASE = MANIFEST["testcases"][0]


def _filters(config, option):
    return {
        item.strip()
        for value in config.getoption(option) or []
        for item in value.split(",")
        if item.strip()
    }


def _select(request, case_name):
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
    if models and not models.intersection({FAMILY, MANIFEST["name"], case_name}):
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


def _checkpoint():
    from huggingface_hub import hf_hub_download

    needed = (
        "config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
        "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer_config.json", "vocab.json",
    )
    files = [
        Path(hf_hub_download(
            repo_id=MANIFEST["hf_id"], filename=name, revision=MANIFEST["hf_revision"],
            local_files_only=True,
        ))
        for name in needed
    ]
    return files[0].parent


def _run_json(command):
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=120)
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 1, result.stdout
    return json.loads(lines[0])


def _read_audio(path):
    with wave.open(str(path)) as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        assert source.getframerate() == 16000
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768


def _reference(checkpoint, waveform):
    import torch
    from transformers import Speech2TextForConditionalGeneration, Speech2TextProcessor

    processor = Speech2TextProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = Speech2TextForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, attn_implementation="eager"
    ).eval()
    features = processor(waveform, sampling_rate=16000, return_tensors="pt")
    with torch.inference_mode():
        reference_ids = model.generate(
            features.input_features, attention_mask=features.attention_mask
        )[0]
    assert reference_ids[0].item() == model.config.decoder_start_token_id
    return {
        "text": processor.decode(reference_ids, skip_special_tokens=True),
        "token_ids": reference_ids[1:].tolist(),
    }


def _record_comparison(tmp_path, native, reference):
    scope = "independent_reference"
    native_path = tmp_path / "native.json"
    reference_path = tmp_path / "reference.json"
    native_path.write_text(json.dumps(native), encoding="utf-8")
    reference_path.write_text(json.dumps(reference), encoding="utf-8")
    checks = []
    for name, label in (("text", "Exact transcript"), ("token_ids", "Exact decoder token IDs")):
        equal = native[name] == reference[name]
        checks.append({
            "name": name, "label": label, "scope": scope, "actual": int(equal),
            "operator": "==", "expected": 1, "passed": equal,
        })
    record_evidence("reference_comparison", {
        "label": "English speech transcription", "scope": scope, "enforced": True,
        "native": native_path, "reference": reference_path, "checks": checks,
    })


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_e2e(request, tmp_path, case_name):
    _select(request, case_name)
    checkpoint = _checkpoint()
    audio = ROOT / CASE["test_input_audio"]
    bundle = tmp_path / MANIFEST["bundle"]
    waveform = _read_audio(audio)
    pcm_path = tmp_path / "input.pcm"
    waveform.tofile(pcm_path)
    reference = _reference(checkpoint, waveform)
    assert reference["text"].strip() and reference["token_ids"][-1] == 2
    build(BuildRequest(
        model_dir=checkpoint, output_path=bundle, family=FAMILY,
        task=MANIFEST["task"], precision=MANIFEST["precision"],
        tensor_parallel_size=MANIFEST["tensor_parallel_size"],
    ))

    binary = Path(os.environ["TRTMC_BINARY"]).resolve(strict=True)
    root = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve(strict=True)
    command = [binary, "transcribe", bundle, "--runtime-root", root, "--input", audio]
    native = _run_json(command)
    native_text, native_ids = native["text"], native["token_ids"]
    reference_text, reference_ids = reference["text"], reference["token_ids"]
    record_evidence("inputs", {"audio": audio})
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    _record_comparison(tmp_path, native, reference)
    assert native_text == reference_text
    assert native_ids == reference_ids

    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve(strict=True)
    for language in ("c", "cpp"):
        consumer = (build_dir / f"test_{FAMILY}_sdk_{language}").resolve(strict=True)
        sdk = _run_json([consumer, bundle, root, pcm_path])
        assert sdk == reference
