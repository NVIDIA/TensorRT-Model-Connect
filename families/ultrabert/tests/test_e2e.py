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
from tools.variant_coverage import covers_variant

FAMILY = "ultrabert"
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
    manifest = CASES[case_name][0]
    return (
        bool(models or cases)
        and (not models or bool(models & {FAMILY, manifest["name"], case_name}))
        and (not cases or case_name in cases)
    )


def _compare_features(reference, actual, ids, case):
    import torch

    inputs = torch.tensor([ids])
    with torch.inference_mode():
        expected = reference(
            input_ids=inputs, attention_mask=torch.ones_like(inputs)
        ).last_hidden_state.numpy()[0]
    assert actual["shape"] == list(expected.shape)
    native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
    record_evidence("inputs", {"token_ids": ids})
    record_evidence("native", native)
    record_evidence("reference", expected)
    assert np.isfinite(native).all()
    if "max_relative_l2" not in case:
        np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
        return
    # 16-bit and FP8 cases bound the relative L2 error and the mean per-token cosine
    # (single tokens of the synthetic IDs move more in 16 bits, as they do in PyTorch fp16).
    cosine = (native * expected).sum(-1) / (
        np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
    )
    relative_l2 = float(np.linalg.norm(native - expected) / np.linalg.norm(expected))
    print(
        f"ultrabert {case['name']} {len(ids)} tokens: min cosine {cosine.min():.6f}, "
        f"mean cosine {cosine.mean():.6f}, relative L2 {relative_l2:.5f}"
    )
    assert cosine.mean() >= case["min_mean_cosine"]
    assert relative_l2 <= case["max_relative_l2"]


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="fp16", quantization="fp8")
@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select ultrabert with an explicit E2E selector")
    import torch
    from safetensors.torch import load_file

    from .reference.configuration_ultrabert import UltrabertConfig
    from .reference.modeling_ultrabert import UltrabertModel

    manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_ULTRABERT_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    sdk = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"]) / "test_ultrabert_sdk_cpp"
    assert (runtime / "libtrtmc_model_ultrabert.so").is_file()
    assert sdk.is_file(), f"selected E2E requires {sdk}"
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
            manifest["task"],
            *arguments,
        ]

    def token_ids(length):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 0  # Zero participates in attention like every supplied ID.
        return ids

    max_length = manifest["max_sequence_length"]
    for length in (1, 5, 128, 129, max_length):
        ids = token_ids(length)
        completed = subprocess.run(
            invocation(["--token-ids", json.dumps(ids)]),
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        actual = json.loads(completed.stdout)
        _compare_features(reference, actual, ids, case)
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["tokens"]
        )
    short = token_ids(5)
    # Run one model instance through shape changes and different final token IDs.
    requests = (short, token_ids(max_length), short[::-1])
    completed = subprocess.run(
        [str(sdk), str(bundle), str(runtime)],
        input=json.dumps(requests),
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    for output, ids in zip(json.loads(completed.stdout), requests, strict=True):
        _compare_features(reference, output, ids, case)

    bad_count = "ultrabert token count is outside the built sequence profile"
    bad_id = "ultrabert token ID is outside the checkpoint vocabulary"
    invalid_inputs = (
        (["--token-ids", "[]"], bad_count),
        (["--token-ids", "[-1]"], bad_id),
        (["--token-ids", json.dumps([reference.config.vocab_size])], bad_id),
        (["--token-ids", json.dumps([2] * (manifest["max_sequence_length"] + 1))], bad_count),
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
