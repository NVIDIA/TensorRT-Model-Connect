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

FAMILY = "funnel"
TASKS = frozenset({"text_to_token_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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
        and (not models or bool(models & {FAMILY, manifest_name}))
        and (not cases or case_name in cases)
    )


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(case_name, pytestconfig, tmp_path):
    manifest, case = CASES[case_name]
    if not _selected(pytestconfig, case_name, manifest["name"]):
        pytest.skip("select funnel with an explicit E2E selector")
    from tools.e2e_evidence import evidence_stage, record_evidence

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    import torch
    from transformers import FunnelModel

    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_FUNNEL_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_funnel.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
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
    reference = FunnelModel.from_pretrained(model_dir).eval()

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

    sequences = case.get("token_ids")
    if sequences is None:
        sequences = []
        for length in (1, 5, 13, 32, 64, 5):
            ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
            if length > 1:
                ids[1] = reference.config.vocab_size - 1
            if length > 2:
                ids[2] = 0  # All supplied IDs are valid; zero is not implicitly masked.
            sequences.append(ids)
    for ids in sequences:
        length = len(ids)
        record_evidence("inputs", {"token_ids": ids})
        with evidence_stage("native"):
            completed = subprocess.run(
                invocation(["--token-ids", json.dumps(ids)]),
                check=True,
                capture_output=True,
                text=True,
                timeout=60,
            )
            actual = json.loads(completed.stdout)
            record_evidence("native", actual)
        capacity = manifest["max_sequence_length"]
        # This checkpoint does not declare a padding ID. The family uses ID 0
        # only for appended, explicitly masked slots.
        padding = reference.config.pad_token_id if reference.config.pad_token_id is not None else 0
        inputs = torch.tensor([ids + [padding] * (capacity - length)])
        mask = torch.tensor([[1] * length + [0] * (capacity - length)])
        with evidence_stage("reference"):
            with torch.inference_mode():
                expected = reference(
                    input_ids=inputs, attention_mask=mask
                ).last_hidden_state.numpy()[0, :length]
            record_evidence("reference", expected)
        with evidence_stage("compare"):
            assert actual["shape"] == list(expected.shape)
            native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
            assert np.isfinite(native).all()
            if "max_relative_l2" in case:
                # 16-bit engines: bound each token row's error against its norm.
                error = np.linalg.norm(native - expected, axis=-1) / np.linalg.norm(
                    expected, axis=-1
                )
                cosine = (native * expected).sum(-1) / (
                    np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
                )
                assert error.max() <= case["max_relative_l2"], (length, error.max())
                assert cosine.min() >= case["min_cosine"], (length, cosine.min())
            else:
                np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
            assert [token["token_id"] for token in actual["tokens"]] == ids
            assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
            assert all(
                token["input_index"] == 0 and token["byte_offsets"] is None
                for token in actual["tokens"]
            )
    for arguments in (
        ["--token-ids", "[]"],
        ["--token-ids", "[-1]"],
        ["--token-ids", "[30522]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
