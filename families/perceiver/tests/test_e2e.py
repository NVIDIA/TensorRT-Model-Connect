# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Masked byte IDs -> native latent encoder and selected decoder -> full reference scores."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "perceiver"
TASKS = frozenset({"masked_text_to_token_scores"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/perceiver.json").read_text())


def _selected(config, case_name):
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
        and (not models or bool(models & {FAMILY, case_name}))
        and (not cases or case_name in cases)
    )


@pytest.mark.parametrize("case_name", [case["name"] for case in MANIFEST["testcases"]])
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select perceiver with an explicit E2E selector")
    import torch
    from transformers import PerceiverForMaskedLM

    record_evidence("inputs", {"manifest": MANIFEST, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_PERCEIVER_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_perceiver.so").is_file()
    bundle = tmp_path / MANIFEST["bundle"]
    build(
        BuildRequest(
            Path(model_dir),
            bundle,
            FAMILY,
            MANIFEST["task"],
            MANIFEST["precision"],
            tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            max_sequence_length=MANIFEST["max_sequence_length"],
        )
    )
    torch.set_num_threads(4)
    reference = PerceiverForMaskedLM.from_pretrained(model_dir).eval()

    def invocation(arguments):
        return [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime),
            "--task",
            MANIFEST["task"],
            *arguments,
        ]

    for length in (1, 5, 13, 32, 64, 5):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        ids[0] = 3
        if length > 3:
            ids[-2] = 3
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 0  # All supplied IDs are valid; padding is not inferred.
        record_evidence("inputs", {"token_ids": ids})
        completed = subprocess.run(
            invocation(["--token-ids", json.dumps(ids)]),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        actual = json.loads(completed.stdout)
        assert actual["vocabulary_id"] == "deepmind/language-perceiver"
        inputs = torch.tensor([ids])
        with torch.inference_mode():
            expected = reference(
                inputs=inputs, attention_mask=torch.ones_like(inputs)
            ).logits.numpy()[0]
        selected = [index for index, token in enumerate(ids) if token == 3]
        expected = expected[selected]
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["logits"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        record_evidence("reference", expected)
        assert np.isfinite(native).all()
        np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
        assert [token["token_id"] for token in actual["positions"]] == [3] * len(selected)
        assert [token["token_index"] for token in actual["positions"]] == selected
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["positions"]
        )
    for arguments in (
        ["--token-ids", "[]"],
        ["--token-ids", "[-1]"],
        ["--token-ids", "[262]"],
        ["--token-ids", "[0,1,2]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
