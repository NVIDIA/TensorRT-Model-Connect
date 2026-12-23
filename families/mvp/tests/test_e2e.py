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

FAMILY = "mvp"
TASKS = frozenset({"text_to_token_features"})
MANIFESTS = {
    path.name: json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
}
# Case name -> (manifest file name, case).
CASES = {
    case["name"]: (source, case)
    for source, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}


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
        and (
            not models or bool(models & {FAMILY, case_name, MANIFESTS[CASES[case_name][0]]["name"]})
        )
        and (not cases or case_name in cases)
    )


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select mvp with an explicit E2E selector")
    import torch
    from transformers import MvpModel

    source, case = CASES[case_name]
    manifest = MANIFESTS[source]
    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_MVP_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_mvp.so").is_file()
    bundle = tmp_path / manifest["bundle"]
    build(
        BuildRequest(
            Path(model_dir),
            bundle,
            FAMILY,
            manifest["task"],
            manifest["precision"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            max_sequence_length=manifest["max_sequence_length"],
        )
    )
    torch.set_num_threads(4)
    reference = MvpModel.from_pretrained(model_dir, dtype=torch.float32).eval().get_encoder()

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

    for length in (1, 5, 13, 32, 64, 5):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 1  # All supplied IDs are valid; padding is not inferred.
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
            ).last_hidden_state.numpy()[0]
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        record_evidence("reference", expected)
        assert np.isfinite(native).all()
        if "max_relative_l2" in case:
            # 16-bit and FP8 engines: bound the error of every token row against the reference.
            error = np.linalg.norm(native - expected, axis=1) / np.linalg.norm(expected, axis=1)
            print(f"{case_name} length {length}: max_row_relative_l2={error.max():.6g}")
            assert error.max() <= case["max_relative_l2"]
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
        ["--token-ids", "[50267]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
