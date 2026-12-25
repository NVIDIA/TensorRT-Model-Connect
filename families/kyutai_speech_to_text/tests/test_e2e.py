# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare the native Kyutai speech transcription task against the pinned Transformers model.

Oracles: a case without ``logit_margin`` (FP32 bundle) must generate exactly the FP32
Transformers model's greedy tokens and text. A case with ``logit_margin`` (bf16 or FP8 bundle,
whose rounding can flip a near tie) passes when every generated token is within that margin of
the FP32 model's largest logit given the same audio and the bundle's own earlier tokens.
"""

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

FAMILY = "kyutai_speech_to_text"
ROOT = Path(__file__).resolve().parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8"))
    for path in sorted((ROOT / "manifests").glob("*.json"))
]
# Every manifest builds the same pinned checkpoint, at its own precision.
assert len({(m["hf_id"], m["hf_revision"]) for m in MANIFESTS}) == 1
MANIFEST = MANIFESTS[0]
OWNER = {case["name"]: manifest for manifest in MANIFESTS for case in manifest["testcases"]}
CASES = {case["name"]: case for manifest in MANIFESTS for case in manifest["testcases"]}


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
    model_cases = set(CASES)
    if models and FAMILY not in models:
        model_cases = {
            name for name, manifest in OWNER.items() if manifest["name"] in models
        } | models.intersection(CASES)
        if not model_cases:
            pytest.skip("another family was selected")
    if testcases and not testcases.intersection(model_cases):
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
    if case_name not in model_cases or (testcases and case_name not in testcases):
        pytest.skip("another testcase was selected")


def _checkpoint():
    from huggingface_hub import hf_hub_download

    needed = (
        "config.json", "generation_config.json", "model.safetensors.index.json",
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "preprocessor_config.json",
        "special_tokens_map.json", "tokenizer_config.json", "tokenizer.json",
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
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=600)
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    assert len(lines) == 1, result.stdout
    return json.loads(lines[0])


def resample_fixture(source, target, repetitions=1):
    with wave.open(str(source)) as infile:
        assert infile.getnchannels() == 1 and infile.getsampwidth() == 2
        assert infile.getframerate() == 16000
        pcm = np.frombuffer(infile.readframes(infile.getnframes()), dtype="<i2")
    input_positions = np.arange(len(pcm), dtype=np.float64)
    output_positions = 2 * np.arange(len(pcm) * 3 // 2, dtype=np.float64) / 3
    resampled = np.rint(np.interp(output_positions, input_positions, pcm)).astype("<i2")
    if repetitions > 1:
        clip_with_pause = np.pad(resampled, (0, 24000))
        resampled = np.concatenate([clip_with_pause] * (repetitions - 1) + [resampled])
    with wave.open(str(target), "wb") as outfile:
        outfile.setnchannels(1)
        outfile.setsampwidth(2)
        outfile.setframerate(24000)
        outfile.writeframes(resampled.tobytes())
    return resampled.astype(np.float32) / 32768


def _reference(checkpoint, waveform, device="cuda", forced=None):
    """FP32 Transformers greedy transcript, or with ``forced`` token IDs, the FP32 logits of every
    step given the same audio and those tokens before it."""
    import torch
    from transformers import (
        KyutaiSpeechToTextForConditionalGeneration,
        KyutaiSpeechToTextProcessor,
        LogitsProcessor,
        LogitsProcessorList,
    )

    class Force(LogitsProcessor):
        def __init__(self):
            self.step = 0

        def __call__(self, input_ids, scores):
            chosen = torch.full_like(scores, -torch.inf)
            chosen[:, forced[self.step]] = 0
            self.step += 1
            return chosen

    processor = KyutaiSpeechToTextProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = KyutaiSpeechToTextForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, attn_implementation="sdpa", dtype=torch.float32,
    ).eval().to(device)
    inputs = processor(audio=waveform, sampling_rate=24000, return_tensors="pt").to(device)
    options = {"do_sample": False, "disable_compile": True}
    if forced is not None:
        options.update(logits_processor=LogitsProcessorList([Force()]), output_logits=True,
                       return_dict_in_generate=True)
    with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        generated = model.generate(**inputs, **options)
    if forced is not None:
        assert generated.sequences[0, 1:].tolist() == forced
        return torch.cat(generated.logits).float().cpu()
    generated = generated[0].tolist()
    assert generated[0] == 48000
    return {
        "text": processor.decode(generated, skip_special_tokens=True),
        "token_ids": generated[1:],
    }


def _greedy_gap(checkpoint, waveform, native, reference):
    """Largest gap between the FP32 model's top logit and the logit of each native token, with
    the same audio and the native tokens before it (zero when the tokens are the reference's)."""
    if native["token_ids"] == reference["token_ids"]:
        return 0.0
    import torch

    logits = _reference(checkpoint, waveform, forced=native["token_ids"])
    chosen = logits[torch.arange(len(native["token_ids"])), torch.tensor(native["token_ids"])]
    return float((logits.max(-1).values - chosen).max())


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


@pytest.mark.parametrize("case_name", list(CASES))
def test_e2e(request, tmp_path, case_name):
    _select(request, case_name)
    checkpoint = _checkpoint()
    case = CASES[case_name]
    repetitions = case.get("test_audio_repetitions", 1)
    audio = tmp_path / "librispeech-24000.wav"
    waveform = resample_fixture(ROOT / case["test_input_audio"], audio, repetitions)
    pcm_path = tmp_path / "input.pcm"
    waveform.tofile(pcm_path)
    reference = _reference(checkpoint, waveform)
    assert reference["text"].lower().count("appeared an object of worship") == repetitions
    assert reference["text"].lower().count("suffered too much unhappiness") == repetitions
    if repetitions > 1:
        assert len(reference["token_ids"]) > 375
    assert len(reference["token_ids"]) == (len(waveform) + 108000) // 1920

    manifest = OWNER[case_name]
    bundle = tmp_path / manifest["bundle"]
    build(BuildRequest(
        model_dir=checkpoint, output_path=bundle, family=FAMILY,
        task=manifest["task"], precision=manifest["precision"],
        quantization=manifest.get("quantization"),
        max_sequence_length=case.get("test_max_sequence_length"),
        tensor_parallel_size=manifest["tensor_parallel_size"],
    ))

    binary = Path(os.environ["TRTMC_BINARY"]).resolve(strict=True)
    root = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve(strict=True)
    native = _run_json([binary, "transcribe", bundle, "--runtime-root", root, "--input", audio])
    native_text, native_ids = native["text"], native["token_ids"]
    reference_text, reference_ids = reference["text"], reference["token_ids"]
    record_evidence("inputs", {"audio": audio})
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    if "logit_margin" in case:
        from transformers import KyutaiSpeechToTextProcessor

        processor = KyutaiSpeechToTextProcessor.from_pretrained(checkpoint, local_files_only=True)
        gap = _greedy_gap(checkpoint, waveform, native, reference)
        print(f"largest greedy logit gap {gap:.4g} (bound {case['logit_margin']}), "
              f"tokens equal to the FP32 reference: {native_ids == reference_ids}", flush=True)
        record_evidence("reference_comparison", {
            "label": "English speech transcription", "scope": "independent_reference",
            "enforced": True, "checks": [{
                "name": "greedy_logit_gap", "label": "Largest greedy logit gap",
                "scope": "independent_reference", "actual": gap, "operator": "<=",
                "expected": case["logit_margin"], "passed": gap <= case["logit_margin"],
            }],
        })
        assert gap <= case["logit_margin"], f"greedy logit gap {gap:.4g} > {case['logit_margin']}"
        assert len(native_ids) == len(reference_ids)
        assert native_text == processor.decode([48000, *native_ids], skip_special_tokens=True)
    else:
        _record_comparison(tmp_path, native, reference)
        assert native_text == reference_text
        assert native_ids == reference_ids

    build_dir = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]).resolve(strict=True)
    for language in ("c", "cpp"):
        consumer = (build_dir / f"test_{FAMILY}_sdk_{language}").resolve(strict=True)
        sdk = _run_json([consumer, bundle, root, pcm_path])
        assert sdk["text"] == native_text
        assert sdk["token_ids"] == native_ids
