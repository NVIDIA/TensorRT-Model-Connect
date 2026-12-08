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

FAMILY = "ultrabert"
TASKS = frozenset({"text_to_token_features"})
MANIFEST = json.loads((Path(__file__).parent / "manifests/ultrabert.json").read_text())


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
        pytest.skip("select ultrabert with an explicit E2E selector")
    import torch
    from safetensors.torch import load_file

    from .reference.configuration_ultrabert import UltrabertConfig
    from .reference.modeling_ultrabert import UltrabertModel

    model_dir = os.environ.get("TRTMC_ULTRABERT_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_ultrabert.so").is_file()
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
    config = UltrabertConfig.from_dict(
        json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    )
    reference = UltrabertModel._from_config(config, attn_implementation="eager")
    tensors = load_file(str(Path(model_dir) / "model.safetensors"), device="cpu")
    reference.load_state_dict(
        {
            key.removeprefix("encoder."): value
            for key, value in tensors.items()
            if key.startswith("encoder.")
        },
        strict=True,
    )
    reference = reference.float().eval()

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

    for length in (1, 5, 128, 129, 192, 5):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 0  # All supplied IDs are valid; zero is not implicitly masked.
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
        assert np.isfinite(native).all()
        np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["tokens"]
        )
    bad_count = "ultrabert token count is outside the built sequence profile"
    bad_id = "ultrabert token ID is outside the checkpoint vocabulary"
    invalid_inputs = (
        (["--token-ids", "[]"], bad_count),
        (["--token-ids", "[-1]"], bad_id),
        (["--token-ids", json.dumps([reference.config.vocab_size])], bad_id),
        (["--token-ids", json.dumps([2] * (MANIFEST["max_sequence_length"] + 1))], bad_count),
        (
            ["--text", "pretokenized IDs are required"],
            "ultrabert token-feature runtime requires pretokenized IDs",
        ),
    )
    for arguments, diagnostic in invalid_inputs:
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        # The SDK converts family argument exceptions to runtime errors at the CLI boundary.
        assert rejected.returncode == 1, rejected.stderr
        assert rejected.stderr.startswith(f"Error: {diagnostic}\n"), rejected.stderr
