# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant


ROOT = Path(__file__).parent
MANIFESTS = [json.loads(path.read_text()) for path in sorted((ROOT / "manifests").glob("*.json"))]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# fp32 bounds; cases of other builds set their own.
BOUNDS = {"atol": 0.001, "rtol": 0.002, "min_cosine": 0.99999, "pair_error": 0.0002}


def _selected(config, manifest, case):
    selected = set()
    for option in ("--e2e-model", "--e2e-testcase"):
        for value in config.getoption(option) or []:
            selected.update(part.strip() for part in value.split(",") if part.strip())
    if path := config.getoption("--e2e-models-file"):
        selected.update(
            line.strip()
            for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return bool(selected & {manifest["family"], manifest["name"], case["name"]}) or (
        not selected and os.environ.get("TRTMC_E2E") == "1"
    )


def _checkpoint(manifest):
    if directory := os.environ.get("TRTMC_UNISPEECH_SAT_MODEL_DIR"):
        return Path(directory)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


def _waveform(clip):
    with wave.open(str(ROOT / clip["path"]), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
        pcm = audio.readframes(clip["max_samples"])
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


def _cosine(first, second):
    return float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", CASES)
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    bounds = {name: case.get(name, value) for name, value in BOUNDS.items()}
    if not _selected(request.config, manifest, case):
        pytest.skip("real E2E requires an explicit selection")

    import torch
    from transformers import UniSpeechSatForXVector, Wav2Vec2FeatureExtractor

    checkpoint = _checkpoint(manifest)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )
    build_dir = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ["TRTMC_RUNTIME_ROOT"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    target = "test_unispeech_sat_sdk_cpp"
    if not (build_dir / target).is_file():
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", target], check=True, timeout=900
        )

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                checkpoint,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
                quantization=manifest.get("quantization"),
            )
        )

    with evidence_stage("reference"):
        model = UniSpeechSatForXVector.from_pretrained(
            checkpoint,
            local_files_only=True,
            attn_implementation="eager",
            dtype=torch.float32,
            use_safetensors=False,
            weights_only=True,
        ).eval()
        processor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint, local_files_only=True)
        waveforms = [_waveform(clip) for clip in case["clips"]]
        with torch.inference_mode():
            expected = [
                model(
                    **processor(samples, sampling_rate=16000, return_tensors="pt"), return_dict=True
                )
                .embeddings[0]
                .numpy()
                for samples in waveforms
            ]

    with evidence_stage("native"):
        outputs = []
        for index, samples in enumerate(waveforms):
            pcm = tmp_path / f"clip-{index}.f32"
            samples.tofile(pcm)
            command = [str(build_dir / target), str(bundle), str(runtime), str(pcm), "16000"]
            process = subprocess.run(
                command, check=True, capture_output=True, text=True, timeout=180
            )
            outputs.append(json.loads(process.stdout.splitlines()[-1]))
        wrong_rate = subprocess.run(
            [*command[:-1], "8000"], capture_output=True, text=True, timeout=180
        )
        assert wrong_rate.returncode != 0
        assert "mono 16 kHz" in wrong_rate.stderr

    actual = [np.asarray(output["values"], dtype=np.float32) for output in outputs]
    record_evidence("native", outputs)
    record_evidence("reference", [embedding.tolist() for embedding in expected])
    record_evidence("thresholds", bounds)
    pair_error = abs(_cosine(*actual) - _cosine(*expected))
    cosines = [
        _cosine(native, reference) for native, reference in zip(actual, expected, strict=True)
    ]
    print(
        "unispeech_sat",
        case_name,
        {"min_cosine": round(min(cosines), 6), "pair_error": round(pair_error, 6)},
    )
    with evidence_stage("compare"):
        assert len(outputs) == len(expected) == 2
        for output, native, reference in zip(outputs, actual, expected, strict=True):
            assert output["embedding_space"] == ""
            assert output["pooling"] == "statistics" and output["normalization"] == "none"
            assert native.shape == reference.shape == (512,)
            assert np.isfinite(native).all() and np.isfinite(reference).all()
            np.testing.assert_allclose(native, reference, atol=bounds["atol"], rtol=bounds["rtol"])
            assert _cosine(native, reference) >= bounds["min_cosine"]
        assert pair_error <= bounds["pair_error"]
