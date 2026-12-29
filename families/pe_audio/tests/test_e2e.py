# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned PE-Audio frame features through its native Task and PCM CLI."""

import gc
import json
import os
from pathlib import Path
import subprocess
import numpy as np
import pytest
from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
MANIFEST = next(m for m in MANIFESTS if m["name"] == "pe-a-frame-large")
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    file = metafunc.config.getoption("--e2e-models-file")
    if file:
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for manifest, case in CASES.values():
        if models and not models.intersection({"pe_audio", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select PE_AUDIO E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_PE_AUDIO_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures(case):
    import wave

    lengths = [case["samples"]] * 5
    rate = case["sample_rate"]
    t = np.arange(lengths[0], dtype=np.float64) / rate
    tones = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.07 * np.sin(2 * np.pi * 659 * t)
    with wave.open(str(Path(__file__).parent / "data/speech_16k_mono.wav")) as file:
        assert file.getsampwidth() == 2 and file.getnchannels() == 1
        source_rate = file.getframerate()
        voice = (
            np.frombuffer(file.readframes(file.getnframes()), dtype="<i2").astype(np.float64)
            / 32768
        )
    positions = (2.0 + np.arange(lengths[1], dtype=np.float64) / rate) * source_rate
    speech = np.interp(positions, np.arange(len(voice)), voice)
    t = np.arange(lengths[2], dtype=np.float64) / rate
    chirp = (
        0.25
        * np.sin(2 * np.pi * (140 * t + 1800 * t * t))
        * (0.7 + 0.3 * np.cos(2 * np.pi * 3 * t))
    )
    audio = [tones, speech, chirp, np.zeros(lengths[3]), tones.copy()]
    assert speech.std() > 0.005
    return [
        np.rint(np.clip(x, -1, 1) * 32767).astype("<i2").astype(np.float32) / np.float32(32768)
        for x in audio
    ]


def write_pcm16(path, audio, rate):
    import wave

    with wave.open(str(path), "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(np.rint(audio * 32768).astype("<i2").tobytes())


def reference(root, audio, case, tmp_path):
    import torch
    from transformers import PeAudioFrameLevelModel, PeAudioFeatureExtractor

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    processor = PeAudioFeatureExtractor.from_pretrained(root, local_files_only=True)
    model, info = PeAudioFrameLevelModel.from_pretrained(
        root,
        dtype=torch.float32,
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    results = []
    with torch.inference_mode():
        for i, values in enumerate(audio):
            inputs = processor(values, sampling_rate=case["sample_rate"], return_tensors="pt")
            assert inputs["input_values"].shape == (1, 1, case["samples"])
            assert (
                inputs["padding_mask"].shape == (1, case["samples"])
                and inputs["padding_mask"].all()
            )
            features = (
                model.get_audio_embeds(**{k: v.cuda() for k, v in inputs.items()}).cpu().numpy()[0]
            )
            assert features.shape == (case["frames"], case["dim"]) and np.isfinite(features).all()
            np.save(tmp_path / f"reference-{i}.npy", features)
            results.append(
                dict(
                    features=features.reshape(-1).tolist(),
                    frames=case["frames"],
                    dim=case["dim"],
                    sample_rate=case["sample_rate"],
                    hop_length=case["hop_length"],
                )
            )
    assert not np.allclose(results[0]["features"], results[1]["features"], atol=1e-4, rtol=0)
    del model, inputs
    gc.collect()
    torch.cuda.empty_cache()
    return results


def check_features(observed, wanted, case):
    """FP32 cases bound every value; reduced-precision cases bound each frame's cosine
    similarity and the relative error of the whole clip."""
    observed = np.asarray(observed, np.float64).reshape(case["frames"], case["dim"])
    wanted = np.asarray(wanted, np.float64).reshape(case["frames"], case["dim"])
    assert np.isfinite(observed).all()
    if "features_min_cosine" not in case:
        np.testing.assert_allclose(
            observed, wanted, atol=case["features_atol"], rtol=case["features_rtol"]
        )
        return
    norms = np.linalg.norm(observed, axis=1) * np.linalg.norm(wanted, axis=1)
    cosine = (observed * wanted).sum(1) / norms
    relative = np.linalg.norm(observed - wanted) / np.linalg.norm(wanted)
    record_evidence("accuracy", dict(min_cosine=float(cosine.min()), relative=float(relative)))
    assert cosine.min() >= case["features_min_cosine"], cosine.min()
    assert relative <= case["features_max_relative"], relative


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.pe_audio.tests.math_check import check_stages

    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    check_stages()
    root = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    helper_build = ["cmake", "--build", str(native_build), "--target", "pe_audio_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": helper_build})
        subprocess.run(helper_build, check=True, timeout=1800)
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    assert (runtime / "libtrtmc_model_pe_audio.so").is_file()
    audio = fixtures(case)
    record_evidence(
        "inputs",
        dict(
            manifest=manifest,
            case=case,
            fixtures=["tones", "speech", "chirp", "silence", "repeat tones"],
        ),
    )
    record_evidence(
        "checkpoint",
        dict(model_dir=str(root), hf_id=MANIFEST["hf_id"], hf_revision=MANIFEST["hf_revision"]),
    )
    with evidence_stage("reference"):
        expected = reference(root, audio, case, tmp_path)
    assert expected[0] == expected[-1]
    record_evidence("reference", expected)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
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
    paths = []
    for i, values in enumerate(audio):
        path = tmp_path / f"input-{i}.f32"
        values.tofile(path)
        paths.append(str(path))
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(paths))
    with evidence_stage("native"):
        command = [str(native_build / "pe_audio_e2e"), str(bundle), str(runtime), str(inputs)]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
    assert len(actual) == len(expected) and actual[0] == actual[-1]
    for observed, wanted in zip(actual, expected):
        for key in ("frames", "dim", "sample_rate", "hop_length"):
            assert observed[key] == wanted[key]
        check_features(observed["features"], wanted["features"], case)
    wav = tmp_path / "input.wav"
    write_pcm16(wav, audio[0], case["sample_rate"])
    with evidence_stage("cli"):
        command = [
            str(Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))),
            "extract-audio-features",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--input",
            str(wav),
        ]
        completed = subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        observed = json.loads(completed.stdout.strip().splitlines()[-1])
        record_evidence("commands", dict(argv=command))
        for key in ("frames", "dim", "sample_rate", "hop_length"):
            assert observed[key] == expected[0][key]
        check_features(observed["features"], expected[0]["features"], case)
    record_evidence("native", actual)
