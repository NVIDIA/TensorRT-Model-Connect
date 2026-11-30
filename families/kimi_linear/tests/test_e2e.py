# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned KimiLinear MoE parity through native incremental text continuation."""

from __future__ import annotations

import json
import os
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "kimi_linear"
TASKS = frozenset({"text_continuation"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    return (sorted(selected), True)


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


@cache
def _native_test_binary(name: str) -> Path:
    """Build source-only helpers in the configured native test tree."""
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return _required_path(str(build_dir / name), name)


def _record_comparison(tmp_path, label, native, reference, checks):
    """Retain the output pair and the result of already enforced comparisons."""
    if not evidence_enabled():
        return
    import numpy as np

    paths = []
    for role, value in (("native", native), ("reference", reference)):
        if isinstance(value, np.ndarray):
            path = tmp_path / f"{label}-{role}.npz"
            np.savez_compressed(path, output=value)
        else:
            path = tmp_path / f"{label}-{role}.json"
            path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
        paths.append(path)
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": [dict(check, scope="independent_reference") for check in checks],
        },
    )


def _model_dir(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        directory = _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
        assert directory.resolve() == snapshot.resolve(), (
            "Kimi reference code requires the exact pinned cached snapshot; "
            "an arbitrary local override is not trusted"
        )
    return snapshot


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
    return (binary, runtime_root)


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def test_official_checkpoint_e2e(case_name, tmp_path):
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "checkpoint",
        {
            "repo_id": manifest["hf_id"],
            "revision": manifest["hf_revision"],
            "precision": manifest["precision"],
        },
    )
    record_evidence(
        "thresholds",
        {
            key: value
            for key, value in case.items()
            if any(
                word in key
                for word in ("error", "cosine", "atol", "rtol", "snr", "rmse", "max_abs")
            )
        },
    )
    for asset_key in ("image", "test_image", "audio"):
        if asset_key in case:
            for asset_path in (TEST_ROOT / case[asset_key], TEST_ROOT / "data" / case[asset_key]):
                if asset_path.is_file():
                    record_evidence("inputs", {asset_key: asset_path})
                    break
    import gc
    import torch
    import sys

    _, manifest, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
    _, runtime_root = _runtime()
    runner = _native_test_binary("test_kimi_linear_runtime")
    with evidence_stage("comparison"):
        assert runner.is_file()
    case_path, expected_path = tmp_path / "reference-input.json", tmp_path / "reference-output.json"
    case_path.write_text(json.dumps(case))
    # A separate process releases all official-model CUDA allocations before
    # compiling or loading the full native model, including library-held state.
    with evidence_stage("reference"):
        oracle = subprocess.run(
            [
                sys.executable,
                str(TEST_ROOT / "reference.py"),
                str(directory),
                str(case_path),
                str(expected_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=case.get("runtime_timeout_s", 3600),
        )
    record_evidence(
        "reference_process",
        {
            "argv": oracle.args,
            "returncode": oracle.returncode,
            "stdout": (oracle.stdout or "")[-4096:],
            "stderr": (oracle.stderr or "")[-16384:],
        },
    )
    with evidence_stage("comparison"):
        assert oracle.returncode == 0, oracle.stderr + oracle.stdout
    print(oracle.stdout, end="", flush=True)
    expected = json.loads(expected_path.read_text())
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    gc.collect()
    torch.cuda.empty_cache()
    requests = [
        {"prompt": prompt, "max_new_tokens": case["max_new_tokens"]} for prompt in case["prompts"]
    ]
    with evidence_stage("runtime"):
        completed = subprocess.run(
            [str(runner), str(bundle), str(runtime_root)],
            input=json.dumps(requests),
            text=True,
            capture_output=True,
            check=False,
            timeout=case.get("runtime_timeout_s", 3600),
        )
    record_evidence(
        "runtime_process",
        {
            "argv": completed.args,
            "returncode": completed.returncode,
            "stdout": (completed.stdout or "")[-4096:],
            "stderr": (completed.stderr or "")[-16384:],
        },
    )
    with evidence_stage("comparison"):
        assert completed.returncode == 0, completed.stderr + completed.stdout
    payload = json.loads(completed.stdout.splitlines()[-1])
    record_evidence("inputs", {"requests": requests})
    record_evidence("thresholds", {"tokens_and_text": "exact equality for every prompt"})
    record_evidence("native", {"generations": payload})
    record_evidence("reference", {"mode": "hf_transformers", "generations": expected})
    with evidence_stage("comparison"):
        assert payload == expected
    with evidence_stage("comparison"):
        assert all(item["text"].strip() for item in payload)
    _record_comparison(
        tmp_path,
        "greedy-generations",
        payload,
        expected,
        [
            {
                "name": "generation_mismatch",
                "actual": int(payload != expected),
                "operator": "==",
                "expected": 0,
                "passed": payload == expected,
            },
        ],
    )
    print(f"KimiLinear exact native greedy generations: {payload!r}", flush=True)


def test_native_tokenizer(case_name, tmp_path):
    from transformers import AutoTokenizer
    from tiktoken.load import load_tiktoken_bpe
    from families.kimi_linear.tokenizer import PATTERN, export_tokenizer

    _, manifest, _ = CASES[case_name]
    directory = _model_dir(manifest)
    runner = _native_test_binary("test_kimi_linear_tokenizer")
    reference = AutoTokenizer.from_pretrained(directory, trust_remote_code=True)
    assert reference.pat_str == PATTERN
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(export_tokenizer(directory), ensure_ascii=False))
    texts = [
        "",
        "The capital of Germany is",
        "1234567890 42",
        "def f(x):\n    return x + 1\n",
        "Grüße 世界 Αλφα 😀",
        "café cafe\u0301",
        "We're ready.\t\n",
        "aaaaaaa abcabcabc",
        "你你你你 AaBbCc XYZ123456",
        "[BOS]<|im_user|>user<|im_middle|>Hello<|im_end|>",
        "<|reserved_token_163700|>",
    ]
    ranks = load_tiktoken_bpe(str(directory / "tiktoken.model"))
    decode_ids = [
        [ranks[b"\xf0"]],
        [ranks[b"\xf0"], ranks[b"\x9f"]],
        [ranks[b"\x80"]],
        [163584],
        [163839],
        [163700],
        [163597, 163598],
        [ranks[b"a"], 163597, ranks[b"b"]],
        reference.encode("Grüße 世界"),
    ]
    completed = subprocess.run(
        [str(runner), str(path)],
        input=json.dumps({"texts": texts, "decode_ids": decode_ids}),
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr + completed.stdout
    expected = [
        {
            "ids": reference.encode(text),
            "decoded": reference.decode(reference.encode(text), skip_special_tokens=True),
        }
        for text in texts
    ]
    assert json.loads(completed.stdout) == {
        "texts": expected,
        "decoded": [reference.decode(ids, skip_special_tokens=True) for ids in decode_ids],
    }
