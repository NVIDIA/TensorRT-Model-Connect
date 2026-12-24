# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native Task CLI audio with independent Diffusers generation."""

import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import resolve_model
from tools.e2e_evidence import evidence_stage, record_evidence

_ROOT = Path(__file__).parent
_MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((_ROOT / "manifests").glob("*.json"))
    )
}
_CASES = {case["name"]: case for manifest in _MANIFESTS.values() for case in manifest["testcases"]}
_CASE_MANIFEST = {
    case["name"]: name for name, manifest in _MANIFESTS.items() for case in manifest["testcases"]
}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    cfg = metafunc.config

    def selections(option):
        return {
            item.strip()
            for values in cfg.getoption(option, default=[])
            for item in values.split(",")
            if item.strip()
        }

    families = selections("--e2e-model")
    models_file = cfg.getoption("--e2e-models-file", default=None)
    if models_file:
        families.update(
            value
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if (value := line.strip()) and not value.startswith("#")
        )
    cases = selections("--e2e-testcase")
    named_family = bool(families & {"ace_step", *_MANIFESTS, *_CASES})
    direct_test_path = any(
        Path(argument.split("::", 1)[0]).resolve() in {Path(__file__).resolve(), _ROOT.resolve()}
        for argument in cfg.args
    )
    params = []
    for name in _CASES:
        selected = (not families or bool(families & {"ace_step", _CASE_MANIFEST[name], name})) and (
            not cases or name in cases
        )
        if selected and (families or cases or os.environ.get("TRTMC_E2E") == "1"):
            params.append(pytest.param(name, id=name))
        elif not (families or cases):
            params.append(
                pytest.param(
                    name, id=name, marks=pytest.mark.skip(reason="select ACE-Step E2E explicitly")
                )
            )
    if not params and (named_family or (direct_test_path and cases and not families)):
        raise pytest.UsageError(f"ACE-Step E2E selection matched no cases: {sorted(cases)}")
    metafunc.parametrize("case_name", params)


def _noise(seed: int) -> np.ndarray:
    """The public seed contract supplies identical initial latents to both engines."""
    modulus = (1 << 64) - 1

    def uniform():
        nonlocal seed
        seed = (seed + 0x9E3779B97F4A7C15) & modulus
        z = ((seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9) & modulus
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & modulus
        return (((z ^ (z >> 31)) >> 32) + 0.5) * 2.0**-32

    values = np.empty(750 * 64, dtype=np.float32)
    for i in range(0, len(values), 2):
        radius = math.sqrt(-2.0 * math.log(uniform()))
        angle = math.tau * uniform()
        values[i : i + 2] = radius * math.cos(angle), radius * math.sin(angle)
    return values.reshape(1, 750, 64)


@pytest.fixture(scope="module")
def bundle_cache(tmp_path_factory):
    return {"tmp_path_factory": tmp_path_factory, "built": {}}


def _checkpoint_and_bundle(cache, manifest):
    if manifest["name"] not in cache["built"]:
        # One bundle on disk at a time: the BF16 and quantized bundles are 8 to 11 GB each.
        for _, previous in cache["built"].values():
            previous.unlink(missing_ok=True)
        root = resolve_model(manifest["hf_id"], manifest["hf_revision"])
        bundle = cache["tmp_path_factory"].mktemp("ace-step-bundle") / manifest["bundle"]
        build(
            BuildRequest(
                model_dir=root,
                output_path=bundle,
                family="ace_step",
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                tensor_parallel_size=manifest["tensor_parallel_size"],
                max_sequence_length=manifest["max_sequence_length"],
            )
        )
        cache["built"][manifest["name"]] = (root, bundle)
    return cache["built"][manifest["name"]]


def _tokenizer_helper():
    root = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ["TRTMC_RUNTIME_ROOT"]
    return Path(root) / "test_ace_step_tokenizer"


def _reference(checkpoint, prompt, seed, source):
    import torch
    from diffusers import AceStepPipeline

    pipeline = AceStepPipeline.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16
    ).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    tokenizer = subprocess.check_output(
        [_tokenizer_helper(), checkpoint / "tokenizer/tokenizer.json", source],
        text=True,
        timeout=30,
    )
    formatted, _ = pipeline._format_prompt(prompt, audio_duration=30.0)
    native_ids = [int(value) for value in tokenizer.splitlines()]
    reference_ids = pipeline.tokenizer(formatted, truncation=True, max_length=256).input_ids
    record_evidence("caption_tokens", {"native": native_ids, "reference": reference_ids})
    token_differences = abs(len(native_ids) - len(reference_ids)) + sum(
        native != expected for native, expected in zip(native_ids, reference_ids)
    )
    assert token_differences == 0
    inputs = torch.from_numpy(_noise(seed)).to("cuda", dtype=torch.bfloat16)
    with torch.inference_mode():
        result = pipeline(
            prompt=prompt,
            lyrics="",
            audio_duration=30.0,
            num_inference_steps=8,
            guidance_scale=1.0,
            shift=3.0,
            latents=inputs,
        )
        waveform = result.audios[0].transpose(0, 1).float().cpu().numpy()
    return waveform, token_differences


def test_e2e(case_name, bundle_cache, tmp_path, monkeypatch):
    import soundfile as sf
    import torch

    manifest = _MANIFESTS[_CASE_MANIFEST[case_name]]
    case = _CASES[case_name]
    checkpoint, bundle = _checkpoint_and_bundle(bundle_cache, manifest)
    source = _ROOT / "data" / case["prompt_file"]
    prompt = source.read_text(encoding="utf-8").removesuffix("\n")
    seed = case["seed"]
    threshold_file = _ROOT / "thresholds" / f"{case['name']}.json"
    limits = json.loads(threshold_file.read_text(encoding="utf-8"))["threshold_overrides"]
    record_evidence(
        "inputs", {"caption_file": source, "prompt": prompt, "seed": seed, "seconds": 30}
    )
    record_evidence("manifest", manifest)
    record_evidence("thresholds", limits)

    native_path = tmp_path / "native.wav"
    reference_path = tmp_path / "reference.wav"
    with evidence_stage("native"):
        command = [
            os.environ["TRTMC_BINARY"],
            "generate-audio",
            str(bundle),
            "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"],
            "--prompt",
            prompt,
            "--set",
            f"seed={seed}",
            "--output",
            str(native_path),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=300)
        native, sample_rate = sf.read(native_path, dtype="float32", always_2d=True)
        assert sample_rate == 48000
        record_evidence("native", {"audio": native_path, "sample_rate": sample_rate})

    with evidence_stage("reference"):
        torch.cuda.empty_cache()
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
        reference, token_differences = _reference(checkpoint, prompt, seed, source)
        sf.write(reference_path, reference, 48000, subtype="FLOAT")
        record_evidence(
            "reference", {"audio": reference_path, "sample_rate": 48000, "mode": "diffusers"}
        )

    # Calibration on GB300 with TensorRT 11.5 covered two healthy caption pairs
    # (cosine 0.9815–0.9936, relative L2 0.1136–0.1925) and two crossed-caption
    # negative controls (cosine 0.2071–0.2087, relative L2 1.2460–1.2642).
    # The FP8 synthwave case measured cosine 0.981 and relative L2 0.20 on B200 and B300;
    # FP8 input scales x0.3 give 0.887 and 0.46, so its limits are 0.95 and 0.30.
    with evidence_stage("compare"):
        assert native.shape == reference.shape == (30 * 48000, 2)
        assert np.isfinite(native).all() and np.isfinite(reference).all()
        actual = native.astype(np.float64).ravel()
        expected = reference.astype(np.float64).ravel()
        assert np.sqrt(np.mean(actual**2)) >= limits["waveform_rms_min"]
        assert np.sqrt(np.mean(expected**2)) >= limits["waveform_rms_min"]
        cosine = float(
            np.dot(actual, expected) / (np.linalg.norm(actual) * np.linalg.norm(expected))
        )
        relative_l2 = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
        measurements = (
            ("caption_token_differences", token_differences, "==", 0, token_differences == 0),
            (
                "cosine",
                cosine,
                ">=",
                limits["waveform_cosine_min"],
                cosine >= limits["waveform_cosine_min"],
            ),
            (
                "relative_l2",
                relative_l2,
                "<=",
                limits["waveform_relative_l2_max"],
                relative_l2 <= limits["waveform_relative_l2_max"],
            ),
        )
        record_evidence(
            "reference_comparison",
            {
                "label": "Stereo PCM with identical initial noise",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_path,
                "reference": reference_path,
                "checks": [
                    {
                        "name": name,
                        "label": name,
                        "scope": "independent_reference",
                        "actual": value,
                        "operator": op,
                        "expected": limit,
                        "passed": passed,
                    }
                    for name, value, op, limit, passed in measurements
                ],
            },
        )
        assert all(passed for _, _, _, _, passed in measurements), measurements
