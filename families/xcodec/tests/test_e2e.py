# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""X-Codec checkpoint through the native audio codec task and Transformers."""

import json
import os
from pathlib import Path
import struct
import subprocess
import wave

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

from families.xcodec.profile import CODEBOOKS, HOP, MAX_SAMPLES, SAMPLE_RATE

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/xcodec-hubert-general.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]


def _tokens(values):
    return {x.strip() for raw in values for x in raw.split(",") if x.strip()}


def _selected(request):
    model = _tokens(request.config.getoption("--e2e-model"))
    model_file = request.config.getoption("--e2e-models-file")
    if model_file:
        model.update(
            line.strip()
            for line in Path(model_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    case = _tokens(request.config.getoption("--e2e-testcase"))
    owns_model = bool(model & {MANIFEST["family"], MANIFEST["name"], CASE["name"]})
    owns_case = CASE["name"] in case
    if owns_model and case and not owns_case:
        pytest.fail(f"No X-Codec E2E testcase matches {sorted(case)}")
    if owns_case and model and not owns_model:
        pytest.fail(f"No X-Codec E2E model matches {sorted(model)}")
    if case and not model and not owns_case:
        collected = {
            item.callspec.params["case_name"]
            for item in request.session.items
            if (getattr(item, "originalname", None) or "").startswith("test_")
            and (item.originalname or "").endswith("e2e")
            and hasattr(item, "callspec")
            and "case_name" in item.callspec.params
        }
        if not case.intersection(collected):
            pytest.fail(f"No E2E testcase matches {sorted(case)}")
    return owns_model or owns_case


def checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"],
            revision=MANIFEST["hf_revision"],
            local_files_only=True,
        )
    )


def write_input(path, samples):
    pcm = np.rint(np.clip(samples, -1, 32767 / 32768) * 32768).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, len(pcm), "NONE", "not compressed"))
        stream.writeframes(pcm.tobytes())


def read_input(path):
    with wave.open(str(path), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (
            1,
            2,
            SAMPLE_RATE,
        )
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(
            np.float32
        ) / np.float32(32768)


def write_reference(path, waveform):
    payload = np.asarray(waveform, dtype="<f4").tobytes()
    path.write_bytes(
        struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            36 + len(payload),
            b"WAVE",
            b"fmt ",
            16,
            3,
            1,
            SAMPLE_RATE,
            SAMPLE_RATE * 4,
            4,
            32,
            b"data",
            len(payload),
        )
        + payload
    )


def read_native(path):
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    fmt, waveform = None, None
    limit = struct.unpack_from("<I", data, 4)[0] + 8
    assert 12 <= limit == len(data)
    offset = 12
    while offset + 8 <= limit:
        kind, size = struct.unpack_from("<4sI", data, offset)
        offset += 8
        end = offset + size
        assert end + size % 2 <= limit
        if kind == b"fmt ":
            fmt = struct.unpack_from("<HHIIHH", data[offset:end])
        elif kind == b"data":
            waveform = np.frombuffer(data[offset:end], dtype="<f4")
        offset = end + size % 2
    assert fmt == (3, 1, SAMPLE_RATE, SAMPLE_RATE * 4, 4, 32)
    assert waveform is not None and offset == limit
    return waveform


def reference(root, inputs, device):
    import torch
    from transformers import AutoFeatureExtractor, HubertConfig, XcodecConfig, XcodecModel

    assert CASE["reference_precision"] == "fp32"
    config_values = json.loads((root / "config.json").read_text(encoding="utf-8"))
    # Transformers 5.2 follows _name_or_path before reading the embedded
    # HuBERT fields. Instantiate the embedded config explicitly for offline CI.
    config_values["semantic_model_config"] = HubertConfig(**config_values["semantic_model_config"])
    config = XcodecConfig(**config_values)
    model, info = XcodecModel.from_pretrained(
        root,
        config=config,
        trust_remote_code=MANIFEST["trust_remote_code"],
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
    model = model.to(device).eval()
    processor = AutoFeatureExtractor.from_pretrained(root, local_files_only=True)
    results = []
    with torch.inference_mode():
        for path in inputs:
            values = read_input(path)
            encoded = processor(values, sampling_rate=SAMPLE_RATE, return_tensors="pt")
            padded = encoded["input_values"]
            frames = (len(values) + HOP - 1) // HOP
            assert padded.shape == (1, 1, frames * HOP)
            np.testing.assert_array_equal(padded[0, 0, : len(values)].numpy(), values)
            assert not torch.count_nonzero(padded[..., len(values) :]).item()
            output = model(padded.to(device), bandwidth=4)
            codes = output.audio_codes[0].cpu().numpy()
            waveform = output.audio_values[0, 0, : len(values)].cpu().numpy()
            assert codes.shape == (CODEBOOKS, frames)
            assert waveform.shape == values.shape and np.isfinite(waveform).all()
            results.append((codes, waveform))
    return results


def run_cli(binary, runtime, operation, bundle, source, destination, *, check=True):
    args = [
        str(binary),
        operation,
        str(bundle),
        "--runtime-root",
        str(runtime),
        "--input",
        str(source),
        "--output",
        str(destination),
    ]
    record_evidence("commands", {"argv": args})
    return subprocess.run(args, check=check, capture_output=True, text=True, timeout=180)


def _check(name, label, actual, operator, expected):
    return {
        "name": name,
        "label": label,
        "scope": "independent_reference",
        "actual": actual,
        "operator": operator,
        "expected": expected,
        "passed": actual == expected if operator == "==" else actual <= expected,
    }


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_checkpoint_e2e(request, tmp_path, case_name, monkeypatch):
    if not _selected(request):
        pytest.skip("select X-Codec explicitly")
    assert case_name == CASE["name"]
    assert (CASE["codebooks"], CASE["hop_length"], CASE["sample_rate"]) == (
        CODEBOOKS,
        HOP,
        SAMPLE_RATE,
    )
    import torch

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    root = checkpoint()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    binary = Path(os.environ.get("TRTMC_BINARY", runtime / "trtmc"))
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]

    speech = ROOT / "data/speech_16k_mono.wav"
    chirp = tmp_path / "chirp.wav"
    t = np.arange(MAX_SAMPLES, dtype=np.float64) / SAMPLE_RATE
    write_input(chirp, 0.2 * np.sin(2 * np.pi * (190 * t + 280 * t**2)))
    short = tmp_path / "short-tone.wav"
    write_input(short, 0.2 * np.sin(2 * np.pi * 377 * t[:319]))
    # Copy fixtures into tmp_path so the reporter and runtime use the same bytes.
    speech_path = tmp_path / "speech.wav"
    write_input(speech_path, read_input(speech)[: SAMPLE_RATE * 3])
    sources = {
        "Speech recording": speech_path,
        "Chirp at maximum length": chirp,
        "Short tone": short,
    }
    record_evidence("inputs", sources)
    record_evidence(
        "thresholds",
        {
            "code_mismatches": 0,
            "waveform_atol": CASE["waveform_atol"],
            "waveform_rtol": CASE["waveform_rtol"],
        },
    )

    with evidence_stage("reference"):
        expected = reference(root, sources.values(), "cpu")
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

    views, native, references = [], {}, {}
    for index, ((label, source), (expected_codes, expected_pcm)) in enumerate(
        zip(sources.items(), expected, strict=True)
    ):
        encoded = tmp_path / f"codes-{index}.json"
        decoded = tmp_path / f"native-{index}.wav"
        reference_wav = tmp_path / f"reference-{index}.wav"
        with evidence_stage("native"):
            run_cli(binary, runtime, "encode-audio", bundle, source, encoded)
            run_cli(binary, runtime, "decode-audio", bundle, encoded, decoded)
        payload = json.loads(encoded.read_text(encoding="utf-8"))
        assert payload["codebooks"] == CODEBOOKS and payload["sample_rate"] == SAMPLE_RATE
        assert payload["channels"] == 1 and payload["audio_frames"] == expected_pcm.size
        assert payload["frames"] == expected_codes.shape[-1]
        native_codes = np.asarray(payload["codes"]).reshape(expected_codes.shape)
        native_pcm = read_native(decoded)
        assert native_pcm.shape == expected_pcm.shape and np.isfinite(native_pcm).all()
        write_reference(reference_wav, expected_pcm)
        native[label], references[label] = decoded, reference_wav
        for role, path in (
            ("Input", source),
            ("TensorRT", decoded),
            ("Transformers", reference_wav),
        ):
            views.append({"title": f"{label} — {role}", "audio": path})

        # Across these three inputs on B300A / TensorRT 11.4, all 2,848 codes
        # matched and the maximum waveform error was below 0.003 of its bound.
        # Applying an extra tanh or a one-sample delay to reference PCM
        # exceeded the same bound by at least 3.7x or 50x, respectively.
        errors = np.abs(native_pcm - expected_pcm)
        limit = CASE["waveform_atol"] + CASE["waveform_rtol"] * np.abs(expected_pcm)
        checks = [
            _check(
                "code_mismatches",
                "Codebook index mismatches",
                int(np.count_nonzero(native_codes != expected_codes)),
                "==",
                0,
            ),
            _check(
                "waveform_error_ratio",
                "Maximum error / allowed error",
                float(np.max(errors / limit)),
                "<=",
                1.0,
            ),
        ]
        record_evidence(
            "reference_comparison",
            {
                "label": label,
                "scope": "independent_reference",
                "enforced": True,
                "native": decoded,
                "reference": reference_wav,
                "checks": checks,
            },
        )
        assert all(check["passed"] for check in checks), checks

    record_evidence("native", native)
    record_evidence("reference", references)
    record_evidence("views", views)
    # A wrong codebook index must fail before entering TensorRT.
    payload["codes"][0] = 1024
    invalid_codes = tmp_path / "invalid-codes.json"
    invalid_codes.write_text(json.dumps(payload), encoding="utf-8")
    rejected = run_cli(
        binary,
        runtime,
        "decode-audio",
        bundle,
        invalid_codes,
        tmp_path / "rejected.wav",
        check=False,
    )
    assert rejected.returncode != 0 and "outside [0,1024)" in rejected.stderr
