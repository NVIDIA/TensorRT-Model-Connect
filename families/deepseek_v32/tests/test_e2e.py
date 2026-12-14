# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate DeepSeek V3.2 native generation and sparse attention dispatch."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence

ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/deepseek-v3.2.json").read_text())
FAMILY = MANIFEST["family"]


def selected(config, case):
    models = {x.strip() for raw in config.getoption("--e2e-model") for x in raw.split(",")}
    cases = {x.strip() for raw in config.getoption("--e2e-testcase") for x in raw.split(",")}
    model_file = config.getoption("--e2e-models-file")
    if model_file:
        models.update(line.strip() for line in Path(model_file).read_text().splitlines() if line.strip())
    return case in cases or (not cases and bool({FAMILY, MANIFEST["name"]} & models))


@pytest.mark.e2e
def test_runtime_sparse_dispatch(pytestconfig, tmp_path):
    if not (
        selected(pytestconfig, "deepseek-v3.2-runtime-sparse-dispatch")
        or selected(pytestconfig, "deepseek-v3.2-greedy")
    ):
        pytest.skip("select the DeepSeek V3.2 E2E explicitly")
    if os.environ.get("TRTMC_E2E_STOP_AFTER"):
        pytest.skip("the sparse dispatch regression requires native and reference execution")

    import torch
    from tensorrt_model_connect.build import BuildRequest, build

    from families.deepseek_v32.tests.components.runtime_dispatch import CAPACITY, INDEX_TOPK, make_checkpoint
    from families.deepseek_v32.tests.reference import Reference

    thread_count = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        checkpoint = tmp_path / "checkpoint"
        tokenizer = make_checkpoint(checkpoint)
        bundle = tmp_path / "sparse-dispatch.bundle"
        build(BuildRequest(
            model_dir=checkpoint, output_path=bundle, family=FAMILY, task=MANIFEST["task"],
            precision="bf16", max_sequence_length=CAPACITY,
        ))
        reference = Reference(checkpoint)
        for keys in (INDEX_TOPK, INDEX_TOPK + 1):
            length = keys - 1  # The runtime prepends BOS to the tokenized prompt.
            prompt = "ab" * (length // 2) + "a" * (length % 2)
            ids = [reference.config.bos_token_id, *tokenizer.encode(prompt, add_special_tokens=False).ids]
            assert len(ids) == keys
            command = [
                os.environ["TRTMC_BINARY"], "run", str(bundle), "--runtime-root",
                os.environ["TRTMC_RUNTIME_ROOT"], "--prompt", prompt, "--max-new-tokens", "1",
            ]
            run = subprocess.run(command, capture_output=True, text=True, timeout=300)
            # The dense plan cannot accept more than INDEX_TOPK keys.
            assert run.returncode == 0, f"{keys} keys: {run.stderr}"
            native = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("{")))
            expected = reference.greedy(ids, 1)
            assert expected and native["token_ids"] == expected, f"{keys} keys"
    finally:
        torch.set_num_threads(thread_count)


@pytest.mark.e2e
@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, case_name, tmp_path):
    if not selected(pytestconfig, case_name):
        pytest.skip("select the DeepSeek V3.2 E2E explicitly")
    import torch
    from huggingface_hub import snapshot_download
    from tensorrt_model_connect.build import BuildRequest, build
    from transformers import AutoTokenizer

    from families.deepseek_v32.tests.reference import Reference

    case = next(case for case in MANIFEST["testcases"] if case["name"] == case_name)
    checkpoint_dir = os.environ.get("TRTMC_DEEPSEEK_V32_MODEL_DIR")
    if checkpoint_dir:
        checkpoint = Path(checkpoint_dir)
        identity = {"source": "local_override", "path": str(checkpoint)}
    else:
        checkpoint = Path(snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True,
        ))
        identity = {
            "source": "hub_snapshot", "repository": MANIFEST["hf_id"],
            "revision": MANIFEST["hf_revision"],
        }
    prompt = case["prompt"]
    limit = case["max_new_tokens"]
    record_evidence("inputs", {"prompt": prompt, "checkpoint": identity})
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir=checkpoint, output_path=bundle, family=FAMILY, task=MANIFEST["task"],
            precision=MANIFEST["precision"], max_sequence_length=MANIFEST["max_sequence_length"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
        ))
    with evidence_stage("native"):
        command = [
            os.environ["TRTMC_BINARY"], "run", str(bundle), "--runtime-root",
            os.environ["TRTMC_RUNTIME_ROOT"], "--prompt", prompt, "--max-new-tokens", str(limit),
        ]
        record_evidence("commands", {"argv": command})
        run = subprocess.run(command, capture_output=True, check=True, text=True, timeout=3600)
        native = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("{")))
        record_evidence("native", native)
    with evidence_stage("reference"):
        torch.set_num_threads(16)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        reference = Reference(checkpoint)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        expected = reference.greedy([reference.config.bos_token_id, *ids], limit)
        record_evidence("reference", {"token_ids": expected, "text": tokenizer.decode(expected)})
    with evidence_stage("compare"):
        assert expected
        assert native["token_ids"] == expected
