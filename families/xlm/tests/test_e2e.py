# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "xlm"
TASKS = frozenset({"masked_text_to_token_scores"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# FP32 bounds; fp16 and FP8 cases state their own bounds.
FP32_ATOL = 0.001
FP32_RTOL = 0.0001


def _selected(config, case_name, manifest_name):
    models = set()
    for value in config.getoption("--e2e-model") or []:
        models.update(item.strip() for item in value.split(",") if item.strip())
    selected_file = config.getoption("--e2e-models-file")
    if selected_file:
        models.update(
            line.strip()
            for line in Path(selected_file).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = set()
    for value in config.getoption("--e2e-testcase") or []:
        cases.update(item.strip() for item in value.split(",") if item.strip())
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, manifest_name, case_name}))
        and (not cases or case_name in cases)
    )


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    if not _selected(pytestconfig, case_name, manifest["name"]):
        pytest.skip("select xlm with an explicit E2E selector")
    import torch
    from transformers import XLMWithLMHeadModel

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_XLM_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_xlm.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            Path(model_dir),
            bundle,
            FAMILY,
            manifest["task"],
            manifest["precision"],
            quantization=manifest.get("quantization"),
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
        )
    )
    torch.set_num_threads(4)
    reference = XLMWithLMHeadModel.from_pretrained(model_dir).eval()

    def invocation(arguments):
        return [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--task",
            manifest["task"],
            *arguments,
        ]

    def synthetic(length):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        ids[0] = reference.config.mask_index
        if length > 3:
            ids[-2] = reference.config.mask_index
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 2  # All supplied IDs are valid; padding is not inferred.
        return ids

    # FP8 cases list tokenized English sentences; the others use synthetic ID sequences.
    sequences = case.get("token_id_sequences") or [
        synthetic(length) for length in (1, 5, 13, 32, 64, 5)
    ]
    for ids in sequences:
        record_evidence("inputs", {"token_ids": ids})
        completed = subprocess.run(
            invocation(["--token-ids", json.dumps(ids)]),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        actual = json.loads(completed.stdout)
        inputs = torch.tensor([ids])
        with torch.inference_mode():
            expected = reference(
                input_ids=inputs, attention_mask=torch.ones_like(inputs)
            ).logits.numpy()[0]
        selected = [
            index for index, token in enumerate(ids) if token == reference.config.mask_index
        ]
        expected = expected[selected]
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["logits"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        record_evidence("reference", expected)
        assert np.isfinite(native).all()
        if "max_abs" in case:
            # fp16 and FP8: bounded difference, per-row cosine and top-token changes.
            # A change between tokens whose reference logits are within
            # top1_tolerance is not counted.
            cosine = (native * expected).sum(-1) / (
                np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
            )
            top = native.argmax(-1)
            gap = expected.max(-1) - expected[np.arange(len(top)), top]
            changed = int((gap > case.get("top1_tolerance", 0.0)).sum())
            assert float(np.abs(native - expected).max()) <= case["max_abs"]
            assert float(cosine.min()) >= case.get("min_cosine", -1.0)
            assert changed <= case.get("max_top1_mismatches", 0)
        else:
            np.testing.assert_allclose(native, expected, atol=FP32_ATOL, rtol=FP32_RTOL)
        assert [token["token_id"] for token in actual["positions"]] == [
            reference.config.mask_index
        ] * len(selected)
        assert [token["token_index"] for token in actual["positions"]] == selected
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["positions"]
        )
    for invalid_id in (-1, reference.config.vocab_size):
        ids = [reference.config.mask_index, invalid_id]
        rejected = subprocess.run(
            invocation(["--token-ids", json.dumps(ids)]),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert rejected.returncode != 0
        assert "xlm token ID is outside the checkpoint vocabulary" in rejected.stderr

    for arguments in (
        ["--token-ids", "[]"],
        ["--token-ids", "[0,1,2]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
