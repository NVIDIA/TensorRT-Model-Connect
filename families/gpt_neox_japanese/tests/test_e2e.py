# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features.

Every manifest in ``manifests`` is a case. Its ``tolerances`` bound the native features against
the Transformers FP32 backbone: ``atol`` and ``rtol`` element-wise (``numpy.assert_allclose``)
and, when given, ``cosine_min`` for every token row. The fp32 case keeps the default
``atol=0.001, rtol=0.0001``.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "gpt_neox_japanese"
TASKS = frozenset({"text_to_token_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
DEFAULT_TOLERANCES = {"atol": 0.001, "rtol": 0.0001}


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


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select gpt_neox_japanese with an explicit E2E selector")
    manifest, case = CASES[case_name]
    import torch
    from transformers import GPTNeoXJapaneseModel

    model_dir = os.environ.get("TRTMC_GPT_NEOX_JAPANESE_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_gpt_neox_japanese.so").is_file()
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
    reference, loading = GPTNeoXJapaneseModel.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager", output_loading_info=True
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    reference = reference.eval()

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

    requests = []
    for length in (1, 5, 13, 32, 64, 5):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 0  # All supplied IDs are valid; zero is not implicitly masked.
        requests.append(ids)

    native_build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    runner = native_build / "test_gpt_neox_japanese_runtime"
    if not runner.is_file():
        subprocess.run(
            ["cmake", "--build", str(native_build), "--target", runner.name, "--parallel", "2"],
            check=True,
            timeout=600,
        )
    requests_path = tmp_path / "requests.json"
    requests_path.write_text(json.dumps(requests), encoding="utf-8")
    completed = subprocess.run(
        [str(runner), str(bundle), str(runtime), str(requests_path)],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    record_evidence("inputs", requests)
    tolerances = dict(case.get("tolerances", DEFAULT_TOLERANCES))
    cosine_min = tolerances.pop("cosine_min", None)
    record_evidence("thresholds", dict(tolerances, cosine_min=cosine_min))
    responses = json.loads(completed.stdout)
    assert len(responses) == len(requests)
    for ids, actual in zip(requests, responses, strict=True):
        length = len(ids)
        inputs = torch.tensor([ids])
        with torch.inference_mode():
            expected = reference(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False
            ).last_hidden_state.numpy()[0]
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        record_evidence("reference", expected)
        assert np.isfinite(native).all() and np.isfinite(expected).all()
        cosine = (native * expected).sum(-1) / (
            np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
        )
        print(
            f"gpt_neox_japanese {case_name} length {length}: max abs diff "
            f"{np.abs(native - expected).max():.4g}, min token cosine {cosine.min():.6f}"
        )
        if cosine_min is not None:
            assert cosine.min() >= cosine_min
        np.testing.assert_allclose(native, expected, **tolerances)
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and not token["has_byte_offsets"]
            for token in actual["tokens"]
        )
    for arguments in (
        ["--token-ids", "[]"],
        ["--token-ids", "[-1]"],
        ["--token-ids", "[32000]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
