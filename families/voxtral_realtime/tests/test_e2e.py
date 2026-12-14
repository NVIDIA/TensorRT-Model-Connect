# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native complete-recording task against Transformers and LibriSpeech."""

import json
import os
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/voxtral-realtime-bf16.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}


def _select(config, case):
    def values(option):
        return {name.strip() for group in config.getoption(option, default=[]) or ()
                for name in group.split(",") if name.strip()}

    models = values("--e2e-model")
    selected = values("--e2e-testcase")
    if model_file := config.getoption("--e2e-models-file", default=None):
        models.update(line.strip() for line in Path(model_file).read_text(encoding="utf-8").splitlines()
                      if line.strip() and not line.lstrip().startswith("#"))
    if models and not models.intersection((MANIFEST["family"], MANIFEST["name"], MANIFEST["hf_id"], case)):
        pytest.skip("Voxtral Realtime is outside the requested model selection")
    if selected and case not in selected:
        pytest.skip("Voxtral Realtime is outside the requested case selection")
    if not models and not selected and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select Voxtral Realtime explicitly")


def _words(text):
    return re.findall(r"[\w']+", text.casefold())


def _reference(checkpoint, wav):
    import torch
    from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

    with wave.open(str(wav), "rb") as stream:
        assert (stream.getnchannels(), stream.getframerate(), stream.getsampwidth()) == (1, 16000, 2)
        audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
    settings = {"local_files_only": True, "trust_remote_code": False}
    processor = AutoProcessor.from_pretrained(checkpoint, **settings)
    model, loading = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True, **settings,
    )
    assert not any(loading.values()), loading
    model.eval()
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False)
    ids = output[0, inputs["input_ids"].shape[1]:].tolist()
    return {"text": processor.decode(ids, skip_special_tokens=True), "token_ids": ids,
            "duration_seconds": audio.size / 16000}


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.e2e
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(request, tmp_path, case_name):
    _select(request.config, case_name)
    from huggingface_hub import snapshot_download

    case = CASES[case_name]
    wav = ROOT / "data" / case["audio"]
    transcript = (ROOT / "data" / case["transcript"]).read_text(encoding="utf-8").strip()
    record_evidence("inputs", {"manifest": MANIFEST, "audio": wav, "transcript": transcript})
    checkpoint = Path(snapshot_download(
        MANIFEST["hf_id"], revision=MANIFEST["hf_revision"],
        allow_patterns=["*.json", "model.safetensors"],
    ))
    assert checkpoint.name == MANIFEST["hf_revision"]
    record_evidence("checkpoint", {"hf_revision": checkpoint.name, "hf_id": MANIFEST["hf_id"]})
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(checkpoint, bundle, MANIFEST["family"], MANIFEST["task"], MANIFEST["precision"],
                           tensor_parallel_size=MANIFEST["tensor_parallel_size"],
                           max_sequence_length=MANIFEST["max_sequence_length"]))
    command = [os.environ["TRTMC_BINARY"], "transcribe", str(bundle), "--runtime-root",
               os.environ["TRTMC_RUNTIME_ROOT"], "--input", str(wav)]
    record_evidence("commands", {"argv": command})
    with evidence_stage("native"):
        result = subprocess.run(command, check=True, timeout=600, capture_output=True, text=True)
        native = json.loads(result.stdout)
    record_evidence("native", {**native, "stderr": result.stderr})
    with evidence_stage("reference"):
        reference = _reference(checkpoint, wav)
    record_evidence("reference", reference)
    record_evidence("thresholds", {"word_error_rate": 0.0, "exact_reference_text": True})
    with evidence_stage("compare"):
        assert reference["duration_seconds"] > 23.0
        assert native["token_ids"]
        assert _words(native["text"]) == _words(reference["text"]) == _words(transcript)
        assert native["text"].strip() == reference["text"].strip()
    record_evidence("comparison", {"word_error_rate": 0.0, "word_count": len(_words(transcript)),
                                   "exact_reference_text": True})
