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
from tools.e2e_evidence import record_allclose_comparison, record_evidence

FAMILY = "lxmert"
TASKS = frozenset({"text_to_token_features"})
MANIFESTS = {
    case["name"]: (manifest, case)
    for manifest in (
        json.loads(path.read_text())
        for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
    )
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
        and (not models or bool(models & {FAMILY, case_name}))
        and (not cases or case_name in cases)
    )


def _row_relative_error(native, expected):
    """Largest L2 error of one token row relative to the reference row's norm."""
    difference = np.linalg.norm(native.astype(np.float64) - expected, axis=1)
    return float((difference / np.linalg.norm(expected.astype(np.float64), axis=1)).max())


@pytest.mark.parametrize("case_name", sorted(MANIFESTS))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select lxmert with an explicit E2E selector")
    MANIFEST, case = MANIFESTS[case_name]
    record_evidence("inputs", {"manifest": MANIFEST})
    import torch
    from transformers import LxmertModel

    model_dir = os.environ.get("TRTMC_LXMERT_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_lxmert.so").is_file()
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
    reference, loading = LxmertModel.from_pretrained(model_dir, output_loading_info=True)
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference.eval()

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
        if length > 1:
            ids[1] = 0  # All supplied IDs are valid; zero is not implicitly masked.
        record_evidence("inputs", {"input_values": ids, "operation": "encode token IDs"})
        record_evidence("native", None)
        record_evidence("reference", None)
        completed = subprocess.run(
            invocation(["--token-ids", json.dumps(ids)]),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        actual = json.loads(completed.stdout)
        record_evidence("native", actual)
        inputs = torch.tensor([ids])
        with torch.inference_mode():
            # Explicit token types bind the documented zero-segment input and
            # avoid the reference embedding's absent position_ids attribute.
            expected = reference.embeddings(inputs, token_type_ids=torch.zeros_like(inputs))
            for layer in reference.encoder.layer:
                expected = layer(expected, attention_mask=None)[0]
            expected = expected.numpy()[0]
        record_evidence("reference", {"values": expected})
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        assert np.isfinite(native).all()
        if "max_abs_error" in case:
            # A 16-bit or quantized bundle is bounded per token row and per element.
            maximum = float(np.abs(native - expected).max())
            row = _row_relative_error(native, expected)
            print(
                f"lxmert {case_name} {length} IDs: max_abs={maximum:.4g}, "
                f"max_row_relative={row:.4g}"
            )
            record_evidence(
                "comparison",
                {"max_abs_error": maximum, "max_row_relative_error": row, "bounds": case},
            )
            assert maximum <= case["max_abs_error"]
            assert row <= case["max_row_relative_error"]
        else:
            np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
            record_allclose_comparison(
                f"Token features for {len(ids)} input IDs",
                native,
                expected,
                atol=0.001,
                rtol=0.0001,
            )
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["tokens"]
        )
    for arguments in (
        ["--token-ids", "[]"],
        ["--token-ids", "[-1]"],
        ["--token-ids", json.dumps([reference.config.vocab_size])],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "no tokenizer assets"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        record_evidence(
            "negative_control",
            {
                "arguments": arguments,
                "returncode": rejected.returncode,
                "stderr": rejected.stderr,
            },
        )
        assert rejected.returncode != 0
