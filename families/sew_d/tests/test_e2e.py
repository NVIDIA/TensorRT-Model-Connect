# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native SEW-D task against the pinned Transformers model."""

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

FAMILY = "sew_d"
ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads(
    (ROOT / "manifests" / "sew-d-tiny-100k-ft-ls100h.json").read_text(encoding="utf-8")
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
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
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


def official_reference(model_dir, audio):
    import torch
    from transformers import AutoProcessor, SEWDForCTC

    with wave.open(str(audio)) as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        rate = source.getframerate()
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    waveform = samples.astype(np.float32) / 32768
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
    model = SEWDForCTC.from_pretrained(model_dir, local_files_only=True).eval()
    values = processor(waveform, sampling_rate=rate, return_tensors="pt").input_values
    with torch.inference_mode():
        predicted = model(values).logits[0].argmax(-1).tolist()

    blank = model.config.pad_token_id
    collapsed = [
        token
        for index, token in enumerate(predicted)
        if token != blank and (index == 0 or token != predicted[index - 1])
    ]
    return processor.decode(predicted), collapsed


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


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_e2e(request, tmp_path, case_name):
    _select(request, case_name)
    checkpoint = _checkpoint()
    audio = ROOT / CASE["test_input_audio"]
    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=checkpoint,
            output_path=bundle,
            family=FAMILY,
            task=MANIFEST["task"],
            precision=MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        )
    )
    native = _native(bundle, audio)
    reference_text, reference_ids = official_reference(checkpoint, audio)
    native_text, native_ids = native["text"], native["token_ids"]
    record_evidence("inputs", {"audio": audio})
    record_evidence("native", {"transcript": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    _record_comparison(
        tmp_path,
        {"transcript": native_text, "token_ids": native_ids},
        {"transcript": reference_text, "token_ids": reference_ids},
    )
    assert reference_text and reference_ids
    assert native_text == reference_text
    assert native_ids == reference_ids
