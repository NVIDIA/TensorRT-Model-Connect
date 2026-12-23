# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned UniSpeech frame features through the native PCM CLI."""

import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

HERE = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((HERE / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _checkpoint(manifest):
    if path := os.environ.get("TRTMC_UNISPEECH_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


def _write_wave(path, samples, rate=16000):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(samples.tobytes())


def _selection(config, option):
    return {
        item.strip()
        for value in config.getoption(option)
        for item in value.split(",")
        if item.strip()
    }


def _assert_bounded(case, name, values, expected):
    """Bounds for builds that do not promise fp32 values (fp16, FP8).

    On speech the relative error ``|engine - reference| / |reference|`` over all frames
    and the mean per-frame cosine similarity against the Transformers frames stay
    inside the case's bounds. The silent input has near-degenerate frames, so only its
    relative error is bounded, by ``silence_max_relative_error`` when the case sets it;
    FP8 cases only check that its frames are finite.
    """
    values = values.astype(np.float64)
    relative = float(np.linalg.norm(values - expected) / np.linalg.norm(expected))
    dot = (values * expected).sum(-1)
    cosine = float(
        (dot / (np.linalg.norm(values, axis=-1) * np.linalg.norm(expected, axis=-1))).mean()
    )
    record_evidence(
        "bounded_comparison", {"input": name, "relative_error": relative, "mean_cosine": cosine}
    )
    print(
        "unispeech",
        case["name"],
        name,
        {"relative_error": round(relative, 6), "mean_cosine": round(cosine, 6)},
    )
    if name == "silence":
        if "silence_max_relative_error" in case:
            assert relative <= case["silence_max_relative_error"], (
                f"silence relative error {relative:.6f}"
            )
        return
    assert relative <= case["max_relative_error"], (
        f"relative error {relative:.6f} above {case['max_relative_error']}"
    )
    assert cosine >= case["min_mean_cosine"], (
        f"mean cosine {cosine:.6f} below {case['min_mean_cosine']}"
    )


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    cases = _selection(pytestconfig, "--e2e-testcase")
    models = _selection(pytestconfig, "--e2e-model")
    if path := pytestconfig.getoption("--e2e-models-file"):
        models.update(
            line.strip()
            for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if (
        not (cases or models)
        or (cases and case_name not in cases)
        or (models and not models.intersection({"unispeech", manifest["name"], case_name}))
    ):
        pytest.skip("select UniSpeech E2E explicitly")

    import torch
    from transformers import UniSpeechForPreTraining, Wav2Vec2FeatureExtractor

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    root = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(root))[0] == "unispeech"
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            root,
            bundle,
            manifest["family"],
            manifest["task"],
            manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization"),
        )
    )

    binary = os.environ["TRTMC_BINARY"]
    runtime = os.environ["TRTMC_RUNTIME_ROOT"]
    command = [binary, "extract-audio-features", str(bundle), "--runtime-root", runtime, "--input"]
    fixture = HERE / "data/librispeech-test-clean-6930-75918-0003.wav"
    with wave.open(str(fixture)) as source:
        assert (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (
            1,
            2,
            16000,
        )
        speech = np.frombuffer(source.readframes(32000), dtype="<i2")
    assert speech.size == 32000

    torch.set_num_threads(4)
    reference, loading = UniSpeechForPreTraining.from_pretrained(
        root, local_files_only=True, output_loading_info=True, attn_implementation="eager"
    )
    assert not any(
        loading.get(key) for key in ("missing_keys", "mismatched_keys", "unexpected_keys")
    )
    reference.eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(root, local_files_only=True)
    for name, samples in (
        ("silence", np.zeros(400, dtype="<i2")),
        ("short-speech", speech[:16321]),
        ("full-speech", speech),
    ):
        path = tmp_path / f"{name}.wav"
        _write_wave(path, samples)
        record_evidence("inputs", {"audio": path, "sample_rate": 16000})
        run = subprocess.run(
            [*command, str(path)], check=True, capture_output=True, text=True, timeout=90
        )
        actual = json.loads(run.stdout)
        inputs = processor(
            samples.astype(np.float32) / 32768, sampling_rate=16000, return_tensors="pt"
        )
        with torch.inference_mode():
            expected = reference.unispeech(**inputs).last_hidden_state[0].numpy()
        frames = (samples.size - 400) // 320 + 1
        assert expected.shape == (frames, 1024)
        assert (actual["frames"], actual["dim"], actual["sample_rate"], actual["hop_length"]) == (
            frames,
            1024,
            16000,
            320,
        )
        values = np.asarray(actual["features"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", values)
        record_evidence("reference", expected)
        assert np.isfinite(values).all() and np.isfinite(expected).all()
        if "max_relative_error" in case:
            _assert_bounded(case, name, values, expected)
        else:
            np.testing.assert_allclose(values, expected, atol=0.001, rtol=0.0001)

    invalid = tmp_path / "unsupported-rate.wav"
    _write_wave(invalid, speech, rate=8000)
    result = subprocess.run([*command, str(invalid)], capture_output=True, text=True, timeout=90)
    assert result.returncode == 2 and "mono PCM samples at 16000 Hz" in result.stderr
