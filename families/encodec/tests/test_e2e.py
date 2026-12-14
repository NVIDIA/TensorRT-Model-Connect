# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned ENCODEC checkpoint through the native abstract multimodal Task."""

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

MANIFEST = json.loads((Path(__file__).parent / "manifests/encodec-24khz.json").read_text())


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
    for case in MANIFEST["testcases"]:
        if models and not models.intersection({"encodec", MANIFEST["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select ENCODEC E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint():
    if path := os.environ.get("TRTMC_ENCODEC_MODEL_DIR"):
        return Path(path)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def fixtures(case):
    import wave

    lengths = case["sample_lengths"]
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


def read_float_wav(path):
    import struct

    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    offset, format_data, pcm = 12, None, None
    while offset + 8 <= len(data):
        kind = data[offset : offset + 4]
        size = struct.unpack_from("<I", data, offset + 4)[0]
        content = data[offset + 8 : offset + 8 + size]
        assert len(content) == size
        if kind == b"fmt ":
            format_data = struct.unpack_from("<HHIIHH", content)
        if kind == b"data":
            pcm = np.frombuffer(content, dtype="<f4").copy()
        offset += 8 + size + (size % 2)
    assert format_data is not None and pcm is not None
    assert format_data[0] == 3 and format_data[1] == 1 and format_data[5] == 32
    return format_data[2], pcm


def reference(root, audio, case, tmp_path):
    import torch
    from transformers import EncodecModel, EncodecFeatureExtractor

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = EncodecModel.from_pretrained(
        root,
        dtype=torch.float32,
        trust_remote_code=MANIFEST["trust_remote_code"],
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.cuda().eval()
    processor = EncodecFeatureExtractor.from_pretrained(root)
    results = []
    with torch.inference_mode():
        for i, values in enumerate(audio):
            inputs = processor(values, sampling_rate=case["sample_rate"], return_tensors="pt")
            waveform = inputs["input_values"].cuda()
            assert waveform.shape == (1, 1, 6400)
            encoded = model.encode(waveform, bandwidth=case["bandwidth"])
            assert encoded.audio_scales == [None] and encoded.last_frame_pad_length == 0
            output = model.decode(encoded.audio_codes, encoded.audio_scales).audio_values[0, 0]
            codes = encoded.audio_codes[0, 0].cpu().numpy().astype(np.int32)
            pcm = output.cpu().numpy()
            assert codes.shape == (case["codebooks"], 20)
            assert np.isfinite(pcm).all() and pcm.shape == values.shape
            np.savez(tmp_path / f"reference-{i}.npz", codes=codes, pcm=pcm)
            results.append(dict(codes=codes.reshape(-1).tolist(), pcm=pcm.tolist()))
    del model, waveform, encoded, output
    gc.collect()
    torch.cuda.empty_cache()
    return results


def native_paths():
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or runtime).resolve()
    configured = (native_build / "CMakeCache.txt").is_file() and os.access(native_build, os.W_OK)
    helper = native_build / "encodec_e2e"
    targets = [helper.name]
    if explicit := os.environ.get("TRTMC_BINARY"):
        binary = Path(explicit).resolve()
    elif native_build != runtime and (runtime / "trtmc").is_file():
        binary = runtime / "trtmc"
    else:
        binary = native_build / "trtmc"
        targets.append("trtmc")
    if configured:
        command = ["cmake", "--build", str(native_build), "--target", *targets]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    for exe in (binary, helper):
        assert exe.is_file() and os.access(exe, os.X_OK), f"missing native executable: {exe}"
    return runtime, binary, helper


def test_official_checkpoint_e2e(case_name, tmp_path):
    from families.encodec.tests.math_check import check_stages

    case = next(c for c in MANIFEST["testcases"] if c["name"] == case_name)
    assert MANIFEST["task"] == "audio_to_codec_tokens"
    assert case["reference_precision"] == "fp32"
    check_stages()
    root = checkpoint()
    with evidence_stage("native_helpers"):
        runtime, binary, helper = native_paths()
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    assert (runtime / "libtrtmc_model_encodec.so").is_file()
    audio = fixtures(case)
    import wave
    with wave.open(str(Path(__file__).parent / case["audio_path"])) as source:
        assert (source.getframerate(), source.getnchannels(), source.getsampwidth()) == (24000, 1, 2)
        benchmark_input = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
    np.testing.assert_array_equal(benchmark_input.astype(np.float32) / 32768, audio[0])
    record_evidence("inputs", {"manifest": MANIFEST, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
        },
    )
    with evidence_stage("reference"):
        expected = reference(root, audio, case, tmp_path)
    assert expected[0] == expected[-1]
    record_evidence("reference", expected)
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                MANIFEST["family"],
                MANIFEST["task"],
                MANIFEST["precision"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
        inspect = [str(binary), "inspect", str(bundle)]
        header = json.loads(subprocess.run(inspect, check=True, capture_output=True, text=True,
                                           timeout=60).stdout)
        record_evidence("commands", {"argv": inspect})
        assert header["family"] == MANIFEST["family"]
        assert header["task"] == MANIFEST["task"] == "audio_to_codec_tokens"
    requests = []
    for i, values in enumerate(audio):
        path = tmp_path / f"input-{i}.f32"
        values.tofile(path)
        requests.append(dict(file=str(path), samples=len(values)))
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(helper), str(bundle), str(runtime), str(inputs)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    assert len(actual) == len(expected) and actual[0] == actual[-1]
    for observed, wanted, values in zip(actual, expected, audio):
        assert observed["tested_tasks"] == case["tested_tasks"]
        assert observed["codes"] == wanted["codes"]
        assert (
            observed["codebooks"] == case["codebooks"]
            and observed["sample_rate"] == case["sample_rate"]
        )
        assert observed["audio_frames"] == len(values) and observed["channels"] == 1
        assert observed["frames"] == (len(values) + case["hop_length"] - 1) // case["hop_length"]
        assert (
            observed["codec_id"]
            == "facebook/encodec_24khz@c1dbe2ae3f1de713481a3b3e7c47f357092ee040/1500bps"
        )
        np.testing.assert_allclose(
            observed["pcm"], wanted["pcm"], atol=case["waveform_atol"], rtol=case["waveform_rtol"]
        )
    wav, codes_file, decoded = (
        tmp_path / "input.wav",
        tmp_path / "codes.json",
        tmp_path / "decoded.wav",
    )
    write_pcm16(wav, audio[0], case["sample_rate"])
    with evidence_stage("cli"):
        command = [
            binary,
            "encode-audio",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--input",
            str(wav),
            "--output",
            str(codes_file),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        payload = json.loads(codes_file.read_text())
        assert payload["codes"] == expected[0]["codes"] and payload["audio_frames"] == len(audio[0])
        record_evidence("commands", {"argv": command})
        command = [
            binary,
            "decode-audio",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--input",
            str(codes_file),
            "--output",
            str(decoded),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=180)
        rate, pcm = read_float_wav(decoded)
        assert rate == case["sample_rate"] and pcm.shape == audio[0].shape
        np.testing.assert_allclose(
            pcm, expected[0]["pcm"], atol=case["waveform_atol"], rtol=case["waveform_rtol"]
        )
        record_evidence("commands", {"argv": command})
    record_evidence("native", actual)
