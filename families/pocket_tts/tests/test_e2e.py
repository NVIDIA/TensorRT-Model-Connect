# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build

from ..support import TOKENIZER_ID, TOKENIZER_REVISION
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

ROOT = Path(__file__).resolve().parent
FAMILY = "pocket_tts"
MANIFEST = json.loads((ROOT / "manifests/pocket-tts-en-fp32.json").read_text(encoding="utf-8"))
CASES = {case["name"]: case for case in MANIFEST["testcases"]}
# GB300 with TensorRT 11.5, two prompts: healthy relative L2 <= 5.27e-4.
# Removing Mimi layer scales gave 1.07–1.20. Context 251 and erf GELU
# stayed below the waveform limit, so test_graphs.py tests those directly.
RELATIVE_L2_MAX = 0.005
REFERENCE_MIN_RMS = 0.01


def _values(config, option):
    return {
        item.strip()
        for raw in config.getoption(option) or ()
        for item in raw.split(",")
        if item.strip()
    }


def _selected_cases(config):
    models, cases = _values(config, "--e2e-model"), _values(config, "--e2e-testcase")
    selection_file = config.getoption("--e2e-models-file")
    if selection_file:
        models.update(
            line
            for raw in Path(selection_file).read_text(encoding="utf-8").splitlines()
            if (line := raw.strip()) and not line.startswith("#")
        )
    own_model = bool(models & {FAMILY, MANIFEST["name"], *CASES})
    selected = [
        case
        for case in CASES
        if (not models or models & {FAMILY, MANIFEST["name"], case})
        and (not cases or case in cases)
    ]
    if not selected and (own_model or (not models and cases & CASES.keys())):
        raise pytest.UsageError(
            "No Pocket TTS E2E case matches the combined model and testcase selection"
        )
    if not models and not cases:
        selected = [
            pytest.param(case, marks=pytest.mark.skip(reason="select Pocket TTS E2E explicitly"))
            for case in selected
        ]
    return selected


def pytest_generate_tests(metafunc):
    if "case_name" in metafunc.fixturenames:
        metafunc.parametrize("case_name", _selected_cases(metafunc.config))


def test_selection_scope_rejects_own_mismatch_and_ignores_other_families():
    from types import SimpleNamespace

    def selection(model, testcase):
        values = {
            "--e2e-model": [model],
            "--e2e-testcase": [testcase],
            "--e2e-models-file": None,
        }
        return SimpleNamespace(getoption=values.__getitem__)

    assert _selected_cases(selection("vits", "pocket-tts-en-fp32")) == []
    with pytest.raises(pytest.UsageError, match="No Pocket TTS E2E case"):
        _selected_cases(selection("pocket_tts", "mms-tts-eng-fp32"))


def test_requested_testcase_has_a_collected_e2e(request):
    cases = _values(request.config, "--e2e-testcase")
    if (
        cases
        and not request.config.getoption("--e2e-model")
        and not request.config.getoption("--e2e-models-file")
    ):
        collected = set()
        for item in request.session.items:
            if getattr(item, "originalname", "").endswith("_e2e"):
                callspec = getattr(item, "callspec", None)
                if callspec is not None:
                    name = callspec.params.get("case_name")
                    if isinstance(name, str):
                        collected.add(name)
        assert cases <= collected, f"No collected E2E case for {sorted(cases - collected)}"


def _checkpoint():
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )


def _staged_tokenizer_cache(root):
    assets = os.environ.get("TRTMC_POCKET_TTS_MODEL_DIR")
    if assets is None:
        return None

    (tokenizer,) = MANIFEST["external_files"]
    name = tokenizer["path"]
    expected_url = (
        f"https://huggingface.co/{TOKENIZER_ID}/resolve/{TOKENIZER_REVISION}/tokenizer.model"
    )
    if name != "tokenizer.model" or tokenizer["url"] != expected_url:
        raise ValueError("Pocket TTS external_files must stage the pinned tokenizer")
    staged = Path(assets).resolve() / name
    if not staged.is_file():
        raise FileNotFoundError(f"Pocket TTS staged tokenizer is missing: {staged}")
    # Both consumers address the same pinned revision through the Hub's local cache.
    cache = root / "tokenizer-hub"
    snapshot = (
        cache / f"models--{TOKENIZER_ID.replace('/', '--')}" / "snapshots" / TOKENIZER_REVISION
    )
    snapshot.mkdir(parents=True)
    (snapshot / name).symlink_to(staged)
    return cache


def _wav(path, samples):
    encoded = np.rint(np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        output.writeframes(encoded.tobytes())


def waveform_error(native, reference):
    assert native.ndim == reference.ndim == 1
    assert native.shape == reference.shape and native.size > 0
    assert native.size % 1920 == 0
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    baseline = reference.astype(np.float64)
    energy = np.linalg.norm(baseline)
    assert energy / np.sqrt(reference.size) >= REFERENCE_MIN_RMS
    return float(np.linalg.norm(native - baseline) / energy)


@pytest.fixture(scope="module")
def built_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("pocket-tts")
    from huggingface_hub import constants

    model = _checkpoint()
    tokenizer_cache = _staged_tokenizer_cache(root)
    bundle = root / MANIFEST["bundle"]
    with evidence_stage("build"), pytest.MonkeyPatch.context() as patch:
        if tokenizer_cache is not None:
            patch.setattr(constants, "HF_HUB_CACHE", str(tokenizer_cache))
        build(
            BuildRequest(
                model_dir=model,
                output_path=bundle,
                family=FAMILY,
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    return model, bundle, tokenizer_cache


def _run_checked(command, *, env=None):
    result = subprocess.run(command, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(
            f"{Path(command[0]).name} exited with status {result.returncode}\n"
            f"{result.stdout}{result.stderr}"
        )


def _run_reference(model, prompt_file, reference_file, tokenizer_cache=None):
    reference_python = os.environ.get("TRTMC_POCKET_TTS_REFERENCE_PYTHON", sys.executable)
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    if tokenizer_cache is not None:
        env["HF_HUB_CACHE"] = str(tokenizer_cache)
    _run_checked(
        [reference_python, ROOT / "reference.py", model, prompt_file, reference_file],
        env=env,
    )


@covers_variant(precision="fp32")
def test_independent_reference_e2e(case_name, tmp_path, built_bundle):
    model, bundle, tokenizer_cache = built_bundle
    text = CASES[case_name]["inputs"]["text"]
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(text, encoding="utf-8")
    actual_prompt = prompt_file.read_text(encoding="utf-8")
    record_evidence(
        "inputs", {"prompt": actual_prompt, "prompt_file": prompt_file, "voice": "alba"}
    )
    record_evidence("thresholds", {"max_relative_l2": RELATIVE_L2_MAX})

    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime)).resolve()
    with evidence_stage("reference"):
        reference_file = tmp_path / "reference.npy"
        _run_reference(model, prompt_file, reference_file, tokenizer_cache)
        reference = np.load(reference_file, allow_pickle=False)
    with evidence_stage("native"):
        native_file = tmp_path / "native.f32"
        _run_checked(
            [native_build / "test_pocket_tts_sdk_cpp", bundle, runtime, prompt_file, native_file]
        )
        native = np.fromfile(native_file, dtype="<f4")
        relative_l2 = waveform_error(native, reference)
        native_wav, reference_wav = tmp_path / "native.wav", tmp_path / "reference.wav"
        _wav(native_wav, native)
        _wav(reference_wav, reference)
        record_evidence(
            "native",
            {
                "text": f"24 kHz mono PCM · {native.size} samples",
                "audio": native_wav,
                "sample_rate": 24000,
            },
        )
        record_evidence(
            "reference",
            {
                "text": f"24 kHz mono PCM · {reference.size} samples",
                "audio": reference_wav,
                "sample_rate": 24000,
            },
        )
        record_evidence(
            "reference_comparison",
            {
                "label": "Pocket TTS PCM",
                "scope": "independent_reference",
                "enforced": True,
                "native": native_wav,
                "reference": reference_wav,
                "checks": [
                    {
                        "name": "relative_l2",
                        "label": "Relative L2 waveform error",
                        "scope": "independent_reference",
                        "actual": relative_l2,
                        "operator": "<=",
                        "expected": RELATIVE_L2_MAX,
                        "passed": relative_l2 <= RELATIVE_L2_MAX,
                    }
                ],
            },
        )
        assert relative_l2 <= RELATIVE_L2_MAX
