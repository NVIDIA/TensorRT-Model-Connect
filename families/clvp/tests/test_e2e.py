# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build and run the public speech Task against the pinned upstream waveform."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence
from tools.variant_coverage import covers_variant

from families.clvp.assets import TORTOISE_ID, TORTOISE_REVISION

from .selection import selectors

MANIFEST = json.loads((Path(__file__).parent / "manifests/clvp-fp32.json").read_text())
CASE = MANIFEST["testcases"][0]


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    model_filters, case_filters = selectors(metafunc.config)
    name = CASE["name"]
    clvp_names = {"clvp", MANIFEST["name"], name}
    model_selected = bool(clvp_names & model_filters)
    if model_selected and model_filters <= clvp_names and case_filters and name not in case_filters:
        raise pytest.UsageError(f"CLVP has no selected testcase: {sorted(case_filters)}")
    if not model_filters and not case_filters:
        selected = [
            pytest.param(name, marks=pytest.mark.skip(reason="select the GPU E2E explicitly"))
        ]
    elif (not model_filters or model_selected) and (not case_filters or name in case_filters):
        selected = [name]
    else:
        selected = []
    metafunc.parametrize("case_name", selected)


def _run_checked(argv):
    try:
        subprocess.run(argv, check=True, stderr=subprocess.PIPE, text=True, errors="replace")
    except subprocess.CalledProcessError as error:
        sys.stderr.write(error.stderr)
        raise


def _auxiliary_cache(root):
    from huggingface_hub import snapshot_download

    staged = os.environ.get("TRTMC_CLVP_EXTERNAL_FILES_DIR") or os.environ.get(
        "TRTMC_CLVP_MODEL_DIR"
    )
    if staged is None:
        snapshot = snapshot_download(TORTOISE_ID, revision=TORTOISE_REVISION, local_files_only=True)
        return None, Path(snapshot) / ".models"

    names = ("diffusion_decoder.pth", "rlg_auto.pth", "rlg_diffuser.pth", "vocoder.pth")
    pinned = f"https://huggingface.co/{TORTOISE_ID}/resolve/{TORTOISE_REVISION}/.models/"
    expected = [{"path": name, "url": pinned + name} for name in names]
    if MANIFEST["external_files"] != expected:
        raise ValueError("CLVP external_files must stage the four pinned TorToiSe weights")

    sources = Path(staged).resolve()
    for asset in MANIFEST["external_files"]:
        source = sources / asset["path"]
        if not source.is_file():
            raise FileNotFoundError(f"CLVP staged TorToiSe weight is missing: {source}")

    # Keep the production builder's pinned Hub lookup and the independent
    # reference pointed at the same bytes without modifying the runner's cache.
    cache = root / "tortoise-hub"
    snapshot = (
        cache
        / f"models--{TORTOISE_ID.replace('/', '--')}"
        / "snapshots"
        / TORTOISE_REVISION
        / ".models"
    )
    snapshot.mkdir(parents=True)
    for asset in MANIFEST["external_files"]:
        name = asset["path"]
        (snapshot / name).symlink_to(sources / name)
    return cache, sources


@covers_variant(precision="fp32")
@pytest.mark.gpu
def test_e2e(case_name, tmp_path):
    from huggingface_hub import constants, snapshot_download
    from scipy.io import wavfile
    from tensorrt_model_connect import BuildRequest, build
    from transformers import ClvpTokenizer

    assert case_name == CASE["name"]
    binary = Path(os.environ["TRTMC_BINARY"]).resolve()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"]).resolve()
    model = Path(
        snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    )
    auxiliary_cache, aux_root = _auxiliary_cache(tmp_path)
    text, seed = CASE["inputs"]["text"], CASE["inputs"]["seed"]
    record_evidence("inputs", {"prompt": text, "seed": seed, "language": "en"})
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    with evidence_stage("build"), pytest.MonkeyPatch.context() as patch:
        if auxiliary_cache is not None:
            patch.setattr(constants, "HF_HUB_CACHE", str(auxiliary_cache))
        bundle = tmp_path / MANIFEST["bundle"]
        build(
            BuildRequest(
                model_dir=model,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )
    with evidence_stage("load"):
        _run_checked([str(native_build / "test_clvp_sdk_cpp"), str(bundle), str(runtime)])
        mark_loaded()
    tokenizer = ClvpTokenizer.from_pretrained(model, local_files_only=True)
    tokenizer_inputs = [
        text,
        "Say 'the word'.",
        "Don't stop?!",
        "I said 'go'...",
        "We've  been there.",
        "Mr. Smith",
        "Dr. Who",
        "Mr.St. John",
        "St.Mr.",
        " Hello",
        "hello ",
        'He said "go"',
    ]
    probe = native_build / "test_clvp_tokenizer"
    native_tokens = subprocess.run(
        [str(probe), str(model / "tokenizer.json"), *tokenizer_inputs],
        check=False,
        capture_output=True,
        text=True,
    )
    assert native_tokens.returncode == 0, native_tokens.stderr
    native_ids = [json.loads(line) for line in native_tokens.stdout.splitlines()]
    reference_ids = [
        tokenizer(prompt, add_special_tokens=False)["input_ids"] for prompt in tokenizer_inputs
    ]
    token_checks = [
        {
            "name": f"token_ids_{index}",
            "label": f"Tokenizer probe {index + 1}",
            "scope": "independent_reference",
            "actual": int(native == reference),
            "operator": "==",
            "expected": 1,
            "passed": native == reference,
        }
        for index, (native, reference) in enumerate(zip(native_ids, reference_ids, strict=True))
    ]
    record_evidence(
        "tokenizer_comparison",
        {"prompts": tokenizer_inputs, "native_ids": native_ids, "reference_ids": reference_ids},
    )
    assert native_ids == reference_ids
    reference_wav = tmp_path / "reference.wav"
    with evidence_stage("reference"):
        _run_checked(
            [
                sys.executable,
                "-m",
                "families.clvp.tests.reference",
                str(model),
                text,
                str(seed),
                str(reference_wav),
                str(aux_root),
            ],
        )
        record_evidence("reference", {"audio": reference_wav})
    sdk_outputs = {suffix: tmp_path / f"sdk_{suffix}.f32" for suffix in ("c", "cpp")}
    with evidence_stage("native"):
        native_wav = tmp_path / "native.wav"
        _run_checked(
            [
                str(binary),
                "generate-audio",
                str(bundle),
                "--runtime-root",
                str(runtime),
                "--prompt",
                text,
                "--language",
                "en",
                "--set",
                f"seed={seed}",
                "--output",
                str(native_wav),
            ],
        )
        record_evidence("native", {"audio": native_wav})
        for suffix, sdk_output in sdk_outputs.items():
            _run_checked(
                [
                    str(native_build / f"test_clvp_sdk_{suffix}"),
                    str(bundle),
                    str(runtime),
                    text,
                    str(seed),
                    str(sdk_output),
                ],
            )
    native_rate, native = wavfile.read(native_wav)
    reference_rate, reference = wavfile.read(reference_wav)
    assert native_rate == reference_rate == 24000
    assert native.ndim == reference.ndim == 1 and native.shape == reference.shape
    assert native.dtype == reference.dtype == np.float32
    assert np.isfinite(native).all() and np.isfinite(reference).all()
    assert np.max(np.abs(native)) > 0.01 and np.max(np.abs(reference)) > 0.01
    for suffix, sdk_output in sdk_outputs.items():
        samples = np.fromfile(sdk_output, dtype=np.float32)
        np.testing.assert_array_equal(samples, native, err_msg=f"{suffix} SDK vs CLI")
        record_evidence(f"sdk_{suffix}", {"sample_count": samples.size, "matches_cli": True})
    native64 = native.astype(np.float64)
    reference64 = reference.astype(np.float64)
    rmse = float(np.sqrt(np.mean(np.square(native64 - reference64))))
    correlation = float(np.corrcoef(native64, reference64)[0, 1])
    shifted = np.roll(reference64, reference_rate // 4)
    shifted_correlation = float(np.corrcoef(reference64, shifted)[0, 1])
    shifted_rmse = float(np.sqrt(np.mean(np.square(reference64 - shifted))))
    record_evidence(
        "waveform_control",
        {
            "sample_count": native.size,
            "shift_samples": reference_rate // 4,
            "correlation": shifted_correlation,
            "rmse": shifted_rmse,
        },
    )
    assert shifted_rmse > 0.01 or shifted_correlation < 0.98
    record_evidence(
        "reference_comparison",
        {
            "label": "Waveform against the pinned TorToiSe and Transformers reference",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_wav,
            "reference": reference_wav,
            "checks": [
                *token_checks,
                {
                    "name": "rmse",
                    "label": "Waveform RMSE",
                    "scope": "independent_reference",
                    "actual": rmse,
                    "operator": "<=",
                    "expected": 0.01,
                    "passed": rmse <= 0.01,
                },
                {
                    "name": "correlation",
                    "label": "Pearson correlation",
                    "scope": "independent_reference",
                    "actual": correlation,
                    "operator": ">=",
                    "expected": 0.98,
                    "passed": correlation >= 0.98,
                },
            ],
        },
    )
    assert rmse <= 0.01
    assert correlation >= 0.98
