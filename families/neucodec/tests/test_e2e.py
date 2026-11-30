# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned NeuCodec checkpoint decoding; explicitly selected E2E fails closed."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence

from .test_gpu import run_native

FAMILY = "neucodec"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
MANIFEST = json.loads((MANIFEST_ROOT / "neucodec.json").read_text())
CASE = MANIFEST["testcases"][0]


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = set()
    cases = set()
    for name, target in (("--e2e-model", models), ("--e2e-testcase", cases)):
        for raw in config.getoption(name) or []:
            target.update(item.strip() for item in raw.split(",") if item.strip())
    path = config.getoption("--e2e-models-file")
    if path:
        models.update(
            line.strip()
            for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    selected = (not models or bool(models & {FAMILY, MANIFEST["name"], CASE["name"]})) and (
        not cases or CASE["name"] in cases
    )
    if not models and not cases:
        values = [
            pytest.param(
                CASE["name"],
                marks=pytest.mark.skip(reason="checkpoint E2E requires an explicit E2E selector"),
            )
        ]
    else:
        values = [CASE["name"]] if selected else []
    metafunc.parametrize("case_name", values, ids=[CASE["name"]] if values else [])


def test_official_checkpoint_e2e(case_name, tmp_path, request):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import NeuCodecModel

    assert case_name == CASE["name"]
    assert torch.cuda.is_available(), "selected NeuCodec E2E requires CUDA"
    assert os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "selected NeuCodec E2E requires a native build"
    assert os.environ.get("TRTMC_RUNTIME_ROOT"), "selected NeuCodec E2E requires a runtime root"
    # No arbitrary-directory override: the reference and native builder must
    # use the exact manifest revision, including all model configuration.
    with evidence_stage("checkpoint"):
        directory = Path(
            snapshot_download(
                MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
            )
        )
    record_evidence(
        "checkpoint",
        {
            "hf_id": MANIFEST["hf_id"],
            "hf_revision": MANIFEST["hf_revision"],
            "model_dir": str(directory),
            "revision_status": "pinned_cache_lookup",
        },
    )
    record_evidence("inputs", {"manifest": MANIFEST, "case": CASE})
    record_evidence(
        "thresholds", {"max_abs_error": CASE["max_abs_error"], "min_snr_db": CASE["min_snr_db"]}
    )
    previous = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(previous))
    torch.set_float32_matmul_precision("highest")
    cudnn = torch.backends.cudnn.allow_tf32
    request.addfinalizer(lambda: setattr(torch.backends.cudnn, "allow_tf32", cudnn))
    torch.backends.cudnn.allow_tf32 = False
    reference = (
        NeuCodecModel.from_pretrained(
            directory, dtype=torch.float32, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .cuda()
    )
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=int(MANIFEST["tensor_parallel_size"]),
            )
        )
    record_evidence("bundle", {"path": str(bundle), "manifest": MANIFEST})
    # Decoder parity uses identical codebook histories, including mixed-radix
    # boundaries. This does not qualify speech encoding or perceptual quality.
    for seed in (2769, 2770):
        codes = np.random.default_rng(seed).integers(
            0, 65536, size=MANIFEST["max_sequence_length"], dtype=np.int32
        )
        codes[:4] = [0, 65535, 1, 65534]
        with torch.inference_mode(), evidence_stage("reference"):
            tensor = torch.from_numpy(codes.astype(np.int64))[None, None].cuda()
            expected = reference.decode(audio_codes=tensor).audio_values.flatten().cpu().numpy()
        with evidence_stage("native"):
            actual = run_native(bundle, tmp_path, codes)
        assert actual.shape == expected.shape == (MANIFEST["max_sequence_length"] * 480,)
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        error = actual.astype(np.float64) - expected.astype(np.float64)
        energy = np.sum(expected.astype(np.float64) ** 2)
        assert energy > 1e-12, "reference must produce a nondegenerate waveform"
        maximum = float(np.abs(error).max())
        snr = float(10 * np.log10(energy / max(np.sum(error**2), 1e-30)))
        record_evidence("inputs", {"seed": seed, "audio_codes": codes})
        record_evidence(
            "reference", {"seed": seed, "waveform": expected, "mode": "hf_transformers"}
        )
        record_evidence("native", {"seed": seed, "waveform": actual, "sample_rate": 24000})
        record_evidence("metrics", {"seed": seed, "max_abs_error": maximum, "snr_db": snr})
        assert maximum <= CASE["max_abs_error"]
        assert snr >= CASE["min_snr_db"]
