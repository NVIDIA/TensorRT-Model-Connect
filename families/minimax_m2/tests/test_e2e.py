# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pinned checkpoint to native Task, independent logits, and repeated C++ SDK use."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, record_evidence, record_reference_comparison
from .reference import Reference

FAMILY = "minimax_m2"
TASKS = frozenset({"text_continuation"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def selected(config, name):
    manifest = CASES[name][0]
    models, cases = set(), set()
    for option, values in [("--e2e-model", models), ("--e2e-testcase", cases)]:
        for raw in config.getoption(option) or []:
            values.update(item.strip() for item in raw.split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, manifest["name"], name}))
        and (not cases or name in cases)
    )


def log_softmax(logits):
    logits = logits.astype(np.float64)
    return logits - np.logaddexp.reduce(logits)


@pytest.fixture
def reference_settings():
    import torch

    previous = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.get_num_threads(),
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(4)
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous[0]
        torch.backends.cudnn.allow_tf32 = previous[1]
        torch.set_num_threads(previous[2])


@pytest.mark.e2e
@pytest.mark.gpu
@pytest.mark.parametrize("case_name", list(CASES))
def test_checkpoint_native_and_reference_e2e(case_name, request, tmp_path):
    if not selected(request.config, case_name):
        pytest.skip("select the MiniMax-M2 checkpoint E2E explicitly")
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download

    manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case, "prompt": case["prompt"]})
    assert case["max_new_tokens"] == 1
    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    # Build both consumers before the bundle so the case can run directly from a fresh build tree.
    logits_binary = native_build / "test_minimax_m2_logits"
    sdk_binary = native_build / "test_minimax_m2_sdk_cpp"
    subprocess.run(
        [
            "cmake",
            "--build",
            str(native_build),
            "--parallel",
            "2",
            "--target",
            logits_binary.name,
            sdk_binary.name,
        ],
        check=True,
        timeout=600,
    )
    assert logits_binary.is_file(), "native logits consumer was not built"
    assert sdk_binary.is_file(), "native SDK consumer was not built"
    directory = Path(
        os.environ.get("TRTMC_MINIMAX_M2_MODEL_DIR")
        or snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    )
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    artifacts = tmp_path / FAMILY / case_name
    artifacts.mkdir(parents=True, exist_ok=True)
    # Large bundles use local scratch selected by the caller; reports stay small.
    # A directory holds one bundle per manifest.
    bundle = Path(os.environ.get("TRTMC_MINIMAX_M2_BUNDLE", str(tmp_path)))
    if bundle.is_dir():
        bundle = bundle / manifest["bundle"]
    if not bundle.is_file():
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=FAMILY,
                task=manifest["task"],
                precision=manifest["precision"],
                quantization=manifest.get("quantization"),
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    token_ids = tokenizer.encode(case["prompt"])
    record_evidence("inputs", {"token_ids": token_ids})
    native = artifacts / "native"
    with (artifacts / "native.log").open("w") as stream:
        subprocess.run(
            [
                str(logits_binary),
                str(bundle),
                str(runtime),
                json.dumps(token_ids),
                str(native),
            ],
            check=True,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=21600,
        )
    request.getfixturevalue("reference_settings")
    expected = Reference(directory).logits(token_ids, artifacts / "reference")
    expected.tofile(artifacts / "reference/logits.f32")
    actual = np.fromfile(native / "logits.f32", dtype=np.float32)
    record_evidence("native", {"operation": "prefill logits", "logits": actual})
    record_evidence("reference", {"operation": "prefill logits", "logits": expected})
    assert actual.shape == expected.shape == (200064,)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    maximum = float(np.max(np.abs(actual - expected)))
    next_token = int(expected.argmax())
    record_evidence(
        "comparison",
        {
            "max_abs_logits": maximum,
            "limit": case["max_abs_logits"],
            "native_argmax": int(actual.argmax()),
            "reference_argmax": next_token,
        },
    )
    assert maximum <= case["max_abs_logits"]
    assert int(actual.argmax()) == next_token
    if "max_kl" in case:
        # Next-token KL(reference || native) bounds the whole distribution for fp8.
        reference_log, native_log = log_softmax(expected), log_softmax(actual)
        divergence = float(np.sum(np.exp(reference_log) * (reference_log - native_log)))
        record_evidence("comparison", {"kl": divergence, "kl_limit": case["max_kl"]})
        assert divergence <= case["max_kl"]
    record_reference_comparison(
        "Next-token logits", {"logits": actual}, {"logits": expected},
        [{"name": "max_abs_logits", "scope": "independent_reference", "actual": maximum,
          "operator": "<=", "expected": case["max_abs_logits"], "passed": True}],
    )
    completed = subprocess.run(
        [str(sdk_binary), str(bundle), str(runtime), case["prompt"]],
        check=True,
        capture_output=True,
        text=True,
        timeout=21600,
    )
    results = [json.loads(line) for line in completed.stdout.splitlines() if line.startswith("{")]
    assert len(results) == 2 and results[0] == results[1]
    generation = json.loads((directory / "generation_config.json").read_text())
    eos = generation["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    expected_ids = [] if next_token in eos else [next_token]
    if evidence_enabled():
        answer = {"operation": "SDK generation", **results[0]}
        try:
            answer["text"] = bytes.fromhex(results[0]["text_hex"]).decode()
        except (KeyError, TypeError, ValueError):
            pass  # The original SDK assertion below checks the exact encoding.
        record_evidence("native", answer)
        record_evidence("reference", {
            "operation": "decode reference argmax", "token_ids": expected_ids,
            "text": tokenizer.decode(expected_ids, skip_special_tokens=True),
        })
    assert results[0]["token_ids"] == expected_ids
    assert bytes.fromhex(results[0]["text_hex"]).decode() == tokenizer.decode(
        expected_ids, skip_special_tokens=True
    )
