# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features.

An fp32 bundle must match the FP32 Transformers encoder at ``atol=0.001``, ``rtol=0.0001``.
A case with ``feature_bounds`` (16-bit and quantized bundles) instead bounds the smallest
per-token cosine similarity and the relative error ``|native - reference| / |reference|`` of
every request.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_allclose_comparison, record_evidence

FAMILY = "bigbird_pegasus"
TASKS = frozenset({"text_to_token_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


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


def _feature_errors(native, expected):
    """Smallest per-token cosine similarity and relative Frobenius error."""
    cosine = (native * expected).sum(-1) / (
        np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
    )
    return float(cosine.min()), float(np.linalg.norm(native - expected) / np.linalg.norm(expected))


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select bigbird_pegasus with an explicit E2E selector")
    manifest, case = CASES[case_name]
    bounds = case.get("feature_bounds")
    record_evidence("inputs", {"manifest": manifest})
    import torch
    from transformers import BigBirdPegasusModel

    model_dir = os.environ.get("TRTMC_BIGBIRD_PEGASUS_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_bigbird_pegasus.so").is_file()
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
            quantization=manifest.get("quantization"),
        )
    )
    torch.set_num_threads(4)
    reference = (
        BigBirdPegasusModel.from_pretrained(model_dir, dtype=torch.float32).eval().get_encoder()
    )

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
            ids[2] = 0  # All supplied IDs are valid; zero is not implicitly masked.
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
            expected = reference(
                input_ids=inputs, attention_mask=torch.ones_like(inputs)
            ).last_hidden_state.numpy()[0]
        record_evidence("reference", {"values": expected})
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        assert np.isfinite(native).all()
        if bounds is None:
            np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
            record_allclose_comparison(
                f"Token features for {len(ids)} input IDs",
                native,
                expected,
                atol=0.001,
                rtol=0.0001,
            )
        else:
            cosine, relative = _feature_errors(native, expected)
            print(
                f"BigBirdPegasus features, {length} IDs: min cosine {cosine:.6f} "
                f"(bound {bounds['min_cosine']}), relative error {relative:.5f} "
                f"(bound {bounds['max_relative_error']})"
            )
            record_evidence(
                "feature_bounds",
                {"length": length, "min_cosine": cosine, "relative_error": relative},
            )
            assert cosine >= bounds["min_cosine"], (length, cosine)
            assert relative <= bounds["max_relative_error"], (length, relative)
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["tokens"]
        )
    for arguments in (
        ["--token-ids", "[]"],
        ["--token-ids", "[-1]"],
        ["--token-ids", "[96103]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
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
