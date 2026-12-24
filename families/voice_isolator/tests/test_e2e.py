# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.variant_coverage import covers_variant
from families.voice_isolator.tests.checkpoint import resolve_checkpoint

MANIFESTS = {
    path.stem: json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
}
MANIFEST = MANIFESTS["voice-isolator-v1-offline"]
# Case name -> manifest.
CASES = {
    case["name"]: manifest for manifest in MANIFESTS.values() for case in manifest["testcases"]
}


def test_checkpoint_config_has_expected_family_input():
    assert MANIFEST["checkpoint_config"] == {
        "safetensors_file": "denoiser.safetensors",
        "metadata_key": "config",
    }


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    if file := metafunc.config.getoption("--e2e-models-file"):
        models.update(Path(file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    parameters = []
    # Each E2E test covers the cases of the manifests of its variant.
    variant = metafunc.function.trtmc_variant
    for case_name, manifest in CASES.items():
        if (manifest["precision"], manifest.get("quantization") or "none") != variant:
            continue
        if models and not models.intersection({manifest["family"], manifest["name"], case_name}):
            continue
        if cases and case_name not in cases:
            continue
        marks = (
            []
            if models or cases
            else [pytest.mark.skip(reason="select voice_isolator E2E explicitly")]
        )
        parameters.append(pytest.param(case_name, id=case_name, marks=marks))
    metafunc.parametrize("case_name", parameters)


def checkpoint(overlay_root):
    staged_metadata = os.environ.get("TRTMC_GPU_STAGED_CHECKPOINTS")
    if staged_metadata is not None:
        staged_checkpoints = json.loads(staged_metadata)
        return resolve_checkpoint(
            MANIFEST, None, None, staged_checkpoints, overlay_root
        )

    local_override = os.environ.get("TRTMC_VOICE_ISOLATOR_MODEL_DIR")
    if local_override:
        return resolve_checkpoint(
            MANIFEST, local_override, None, overlay_root=overlay_root
        )
    from huggingface_hub import snapshot_download

    return resolve_checkpoint(MANIFEST, None, snapshot_download, overlay_root=overlay_root)


def fixtures(case):
    t = np.arange(case["samples"], dtype=np.float64) / case["sample_rate"]
    rng = np.random.default_rng(871)
    values = (
        0.15
        * np.sin(2 * np.pi * (140 * t + 15 * t * t))
        * (0.65 + 0.35 * np.cos(2 * np.pi * 2.3 * t))
        + 0.02 * rng.standard_normal(len(t))
    ).astype(np.float32)
    return [values, np.zeros_like(values), values.copy()]


def test_every_manifest_shares_the_checkpoint():
    assert {(m["hf_id"], m["hf_revision"], m["family"]) for m in MANIFESTS.values()} == {
        (MANIFEST["hf_id"], MANIFEST["hf_revision"], MANIFEST["family"])
    }
    assert {(m["precision"], m.get("quantization")) for m in MANIFESTS.values()} == {
        ("fp16", None),
        ("fp16", "fp8"),
        ("fp32", None),
    }


@covers_variant(precision="fp32")
@pytest.mark.gpu
@pytest.mark.trt
def test_checkpoint_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


# fp16 keeps norm statistics, the selective scans, the Mamba output path and the
# bidirectional output projection in FP32; the other parts run in fp16. With TensorRT 11.5
# on 24 noisy LibriSpeech test-clean mixtures the SNR against the FP32 reference was at least
# 55 dB; the synthetic E2E input measured 41.9 dB (B200) and 40.9 dB (B300) and at most
# 5.2e-4 absolute error.
@covers_variant(precision="fp16")
@pytest.mark.gpu
@pytest.mark.trt
def test_fp16_checkpoint_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


# FP8 runs the Mamba in_proj and out_proj projections in FP8 (see quantization.py); with
# TensorRT 11.5 it is 1.17x faster than fp16 on B200 and B300.
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_checkpoint_e2e(case_name, tmp_path):
    _check_case(case_name, tmp_path)


def _check_case(case_name, tmp_path):
    from tools.e2e_evidence import evidence_stage, record_evidence

    import torch
    from safetensors.torch import load_file
    from inworld.voice_isolation.model import VoiceIsolatorConfig, VoiceIsolatorNetwork

    manifest = CASES[case_name]
    case = next(item for item in manifest["testcases"] if item["name"] == case_name)
    assert case["reference_precision"] == "fp32"
    assert manifest["trust_remote_code"] is False
    root, resolved_revision = checkpoint(tmp_path / "checkpoint-overlay")
    assert resolve_family(load_model_metadata(root))[0] == MANIFEST["family"]
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    audio = fixtures(case)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": MANIFEST["hf_id"] if resolved_revision is not None else None,
            "hf_revision": resolved_revision,
            "revision_verified": resolved_revision is not None,
            "source": "huggingface cache" if resolved_revision is not None else "local override",
        },
    )
    with evidence_stage("reference"):
        from safetensors import safe_open

        with safe_open(root / "denoiser.safetensors", framework="pt") as reader:
            config = VoiceIsolatorConfig.from_dict(json.loads(reader.metadata()["config"]))
        reference = VoiceIsolatorNetwork(config).eval()
        reference.load_state_dict(load_file(root / "denoiser.safetensors"), strict=True)
        with torch.inference_mode():
            expected = [
                reference(torch.from_numpy(values[None])).numpy()[0] for values in audio[:2]
            ]
        expected.append(expected[0].copy())
        record_evidence(
            "reference",
            {
                "case_name": case_name,
                "shapes": [value.shape for value in expected],
                "prefixes": [value[:16].tolist() for value in expected],
            },
        )
        for i, values in enumerate(expected):
            np.save(tmp_path / f"reference-{i}.npy", values)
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
    with evidence_stage("native_helpers"):
        command = ["cmake", "--build", str(native), "--target", "voice_isolator_e2e"]
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    requests = []
    for i, values in enumerate(audio):
        path = tmp_path / f"input-{i}.f32"
        values.tofile(path)
        requests.append({"input": str(path), "output": str(tmp_path / f"native-{i}.f32")})
    request_file = tmp_path / "requests.json"
    request_file.write_text(json.dumps(requests))
    with evidence_stage("native"):
        command = [str(native / "voice_isolator_e2e"), str(bundle), str(runtime), str(request_file)]
        record_evidence("commands", {"argv": command})
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=600)
        reports = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("native", {"case_name": case_name, "reports": reports})
    assert len(reports) == len(expected)
    outputs = []
    for report, wanted in zip(reports, expected):
        observed = np.fromfile(report["output"], dtype=np.float32)
        record_evidence(
            "native",
            {"shape": observed.shape, "prefix": observed[:16].tolist()},
        )
        assert observed.shape == wanted.shape == (384000,)
        assert np.isfinite(observed).all()
        assert report["sample_rate"] == 48000 and report["channels"] == 1
        np.testing.assert_allclose(
            observed, wanted, atol=case["waveform_atol"], rtol=case["waveform_rtol"]
        )
        error = np.sum((observed.astype(np.float64) - wanted) ** 2)
        power = np.sum(wanted.astype(np.float64) ** 2)
        snr = float(10 * np.log10(power / max(error, 1e-30))) if power else None
        if snr is not None:
            assert snr >= case["minimum_snr_db"]
        metrics: dict[str, float | str | None] = {
            "max_abs_error": float(np.max(np.abs(observed - wanted))),
            "snr_db": snr,
        }
        if power == 0:
            metrics["snr_status"] = "skipped_reference_power_zero"
        record_evidence("metrics", metrics)
        print(f"{case_name}: max abs error {metrics['max_abs_error']:.3g}, SNR {snr}", flush=True)
        outputs.append(observed)
    np.testing.assert_array_equal(outputs[0], outputs[-1])
