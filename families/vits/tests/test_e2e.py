# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned MMS-TTS checkpoint -> TensorRT bundle -> public speech Task -> PCM."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def pytest_generate_tests(metafunc):
    if "case_name" not in metafunc.fixturenames:
        return
    models, cases = set(), set()
    for value in metafunc.config.getoption("--e2e-model"):
        models.update(value.split(","))
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(Path(models_file).read_text().splitlines())
    for value in metafunc.config.getoption("--e2e-testcase"):
        cases.update(value.split(","))
    selected = bool(models or cases)
    parameters = []
    for manifest, case in CASES.values():
        if models and not models.intersection({"vits", manifest["name"], case["name"]}):
            continue
        if cases and case["name"] not in cases:
            continue
        marks = [] if selected else [pytest.mark.skip(reason="select VITS E2E explicitly")]
        parameters.append(pytest.param(case["name"], id=case["name"], marks=marks))
    metafunc.parametrize("case_name", parameters)


def _checkpoint(manifest):
    if value := os.environ.get("TRTMC_VITS_MODEL_DIR"):
        return Path(value)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )


def _native_helpers(root, native_build, tmp_path):
    import torch
    from transformers import VitsTokenizer

    texts = [
        "Hello, my dog is cute.",
        "  A  B  ",
        "Café and Café",
        "K İ – 0123456789",
        "hello\nworld\t!",
        "A_B's - test",
        "中文 한국어",
        "<unk> k",
        "kk k ak ka",
        "",
        " " * 300 + "hello" + " " * 300,
    ]
    path = tmp_path / "tokenizer-inputs.json"
    path.write_text(json.dumps(texts, ensure_ascii=False))
    result = subprocess.run(
        [str(native_build / "vits_tokenizer"), str(root / "vocab.json"), str(path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    tokenizer = VitsTokenizer.from_pretrained(root, trust_remote_code=False)
    assert json.loads(result.stdout) == [tokenizer.encode(text) for text in texts]
    overflow = subprocess.run(
        [str(native_build / "vits_noise"), "0", "--audio", "1", str(2**63), "2"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert overflow.returncode == 1
    assert "transposed noise sample count overflows" in overflow.stderr
    counts = [1, 2, 9, 16, 17, 31, 32, 33, 148, 383, 10000, 2, 192 * 157]
    for seed in (0, 555, 2027, 2**32 + 555):
        result = subprocess.run(
            [str(native_build / "vits_noise"), str(seed), *map(str, counts)],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        actual = json.loads(result.stdout)
        generator = torch.Generator().manual_seed(seed)
        assert len(actual) == len(counts)
        for values, count in zip(actual, counts):
            expected = torch.randn(count, generator=generator)
            torch.testing.assert_close(torch.tensor(values), expected, atol=2e-6, rtol=2e-6)
        for tokens, frames in ((3, 1), (7, 13), (41, 157)):
            result = subprocess.run(
                [
                    str(native_build / "vits_noise"),
                    str(seed),
                    "--audio",
                    str(tokens),
                    "192",
                    str(frames),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            actual = json.loads(result.stdout)
            torch.manual_seed(seed)
            expected_duration = torch.randn(1, 2, tokens)
            template = torch.empty(1, frames, 192).transpose(1, 2)
            expected_acoustic = torch.randn_like(template)
            torch.testing.assert_close(
                torch.tensor(actual["duration"]),
                expected_duration.reshape(-1),
                atol=2e-6,
                rtol=2e-6,
            )
            torch.testing.assert_close(
                torch.tensor(actual["acoustic"]),
                expected_acoustic.reshape(-1),
                atol=2e-6,
                rtol=2e-6,
            )


def _reference(root, requests):
    import torch
    from transformers import VitsModel, VitsTokenizer

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tokenizer = VitsTokenizer.from_pretrained(root, trust_remote_code=False)
    model = (
        VitsModel.from_pretrained(
            root, dtype=torch.float32, use_safetensors=True, trust_remote_code=False
        )
        .cpu()
        .eval()
    )
    waveforms = []
    for request in requests:
        torch.manual_seed(request["seed"])
        inputs = tokenizer(request["text"], return_tensors="pt")
        with torch.inference_mode():
            result = model(**inputs)
        waveform = result.waveform[0].numpy()
        assert waveform.size == int(result.sequence_lengths[0])
        assert np.isfinite(waveform).all() and np.max(np.abs(waveform)) > 0.01
        waveforms.append(waveform.copy())
    return waveforms


def test_official_checkpoint_e2e(case_name, tmp_path):
    manifest, case = CASES[case_name]
    assert case["reference_precision"] == "fp32"
    subprocess.run(
        [sys.executable, "-m", "families.vits.tests.math_check", str(tmp_path)],
        check=True,
        timeout=300,
    )
    root = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(root))[0] == "vits"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    command = ["cmake", "--build", str(native_build), "--target", "vits_tokenizer", "vits_noise", "vits_e2e"]
    with evidence_stage("native_helpers"):
        record_evidence("commands", {"argv": command})
        subprocess.run(command, check=True, timeout=1800)
    assert (runtime / "libtrtmc_model_vits.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()
    _native_helpers(root, native_build, tmp_path)
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "model_dir": str(root),
            "hf_id": manifest["hf_id"],
            "hf_revision": manifest["hf_revision"],
            "precision": manifest["precision"],
        },
    )
    with evidence_stage("reference"):
        expected = _reference(root, case["requests"])
    np.testing.assert_array_equal(expected[0], expected[-1])
    assert expected[0].shape != expected[1].shape or not np.array_equal(expected[0], expected[1])
    assert expected[0].shape != expected[2].shape or not np.array_equal(expected[0], expected[2])
    for index, waveform in enumerate(expected):
        waveform.tofile(tmp_path / f"reference-{index}.f32")
    record_evidence(
        "reference",
        [
            {"file": str(tmp_path / f"reference-{i}.f32"), "samples": len(wave)}
            for i, wave in enumerate(expected)
        ],
    )
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                root,
                bundle,
                manifest["family"],
                manifest["task"],
                manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    inputs = tmp_path / "requests.json"
    inputs.write_text(json.dumps(case["requests"]))
    with evidence_stage("native"):
        command = [str(native_build / "vits_e2e"), str(bundle), str(runtime), str(inputs), str(tmp_path)]
        native_env = os.environ.copy()
        native_env["LD_LIBRARY_PATH"] = os.pathsep.join(
            part for part in (str(runtime), native_env.get("LD_LIBRARY_PATH")) if part
        )
        libraries = ("libtrtmc_c.so.1", "libtrtmc_runtime.so", "libtrtmc_core.so")
        linkage = subprocess.run(
            ["ldd", command[0]], check=True, capture_output=True, text=True, env=native_env, timeout=30
        ).stdout
        loaded = {}
        for line in linkage.splitlines():
            name, separator, target = line.strip().partition(" => ")
            if separator and name in libraries:
                loaded[name] = Path(target.rsplit(" (", 1)[0]).resolve()
        for name in libraries:
            expected_library = runtime / name
            assert expected_library.is_file() and loaded.get(name) == expected_library.resolve(), (
                name, loaded.get(name), expected_library
            )
        record_evidence("native_libraries", {name: str(path) for name, path in loaded.items()})
        result = subprocess.run(
            command, check=True, text=True, capture_output=True, env=native_env, timeout=300
        )
        actual = json.loads(result.stdout.strip().splitlines()[-1])
        record_evidence("commands", {"argv": command})
    record_evidence("native", [{**item, "file": tmp_path / item["file"]} for item in actual])
    assert len(actual) == len(expected)
    observed, snrs, max_errors = [], [], []
    with evidence_stage("compare"):
        for item, reference in zip(actual, expected):
            assert item["sample_rate"] == 16000 and item["channels"] == 1
            waveform = np.fromfile(tmp_path / item["file"], dtype=np.float32)
            assert item["samples"] == len(reference) == len(waveform)
            assert np.isfinite(waveform).all()
            if "waveform_min_snr_db" in case:
                # fp16 synthesis: bound the error energy and the largest sample error.
                error = waveform.astype(np.float64) - reference
                snr = 10 * np.log10(np.sum(reference.astype(np.float64) ** 2) / np.sum(error**2))
                snrs.append(float(snr))
                max_errors.append(float(np.max(np.abs(error))))
                assert snr >= case["waveform_min_snr_db"], snr
                assert max_errors[-1] <= case["waveform_atol"], max_errors[-1]
            else:
                np.testing.assert_allclose(
                    waveform, reference, atol=case["waveform_atol"], rtol=case["waveform_rtol"]
                )
            observed.append(waveform)
        if snrs:
            record_evidence("snr_db", snrs)
            record_evidence("max_abs_error", max_errors)
        np.testing.assert_array_equal(observed[0], observed[-1])
