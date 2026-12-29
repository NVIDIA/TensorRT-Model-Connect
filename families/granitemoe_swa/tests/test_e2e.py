# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features.

Oracles: an FP32 case must match the FP32 Transformers backbone within ``atol=0.001``,
``rtol=0.0001``. A case with ``min_row_cosine`` (bf16 and quantized bundles) bounds the
cosine of every feature row against the FP32 backbone, and on the tokens of its
``prompt`` it bounds the mean KL divergence and the top-1 agreement of the next-token
distributions of the tied output head against those of the FP32 backbone.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_allclose_comparison, record_evidence

FAMILY = "granitemoe_swa"
TASKS = frozenset({"text_to_token_features"})
# Wall-time budget of one CLI call. Each call loads the whole plan: an FP32 call takes about
# 15 s on an idle B300 (11.3 GiB plan; the same for 1 and 192 tokens) and can pass 60 s on
# a GPU shared with other jobs.
CLI_TIMEOUT_S = 300
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# Every manifest builds the same pinned checkpoint, at its own precision.
assert len({(manifest["hf_id"], manifest["hf_revision"]) for manifest in MANIFESTS}) == 1
MANIFEST = MANIFESTS[0]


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
        and (not models or bool(models & {FAMILY, CASES[case_name][0]["name"], case_name}))
        and (not cases or case_name in cases)
    )


def _next_token_agreement(native, expected, table, scaling):
    """Mean KL divergence and top-1 agreement of the tied head's next-token distributions."""
    import torch

    reference = torch.log_softmax(torch.from_numpy(expected) @ table.T / scaling, -1)
    candidate = torch.log_softmax(torch.from_numpy(native) @ table.T / scaling, -1)
    divergence = (reference.exp() * (reference - candidate)).sum(-1).mean()
    agreement = (reference.argmax(-1) == candidate.argmax(-1)).double().mean()
    return float(divergence), float(agreement)


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select granitemoe_swa with an explicit E2E selector")
    manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest})
    import torch
    from transformers import GraniteMoeSWAModel

    model_dir = os.environ.get("TRTMC_GRANITEMOE_SWA_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            MANIFEST["hf_id"], revision=MANIFEST["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_granitemoe_swa.so").is_file()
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
    reference, loading = GraniteMoeSWAModel.from_pretrained(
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
    for length in (1, 5, 128, 129, 192, 5):
        ids = [int((index * 71 + 2) % reference.config.vocab_size) for index in range(length)]
        if length > 1:
            ids[1] = reference.config.vocab_size - 1
        if length > 2:
            ids[2] = 100256  # All supplied IDs are valid; zero is not implicitly masked.
        requests.append(ids)
    prompt = None
    if "prompt" in case:
        from transformers import AutoTokenizer

        prompt = AutoTokenizer.from_pretrained(model_dir)(case["prompt"]).input_ids
        assert 1 < len(prompt) <= manifest["max_sequence_length"]
        requests.append(prompt)
    for ids in requests:
        length = len(ids)
        record_evidence("inputs", {"input_values": ids, "operation": "encode token IDs"})
        record_evidence("native", None)
        record_evidence("reference", None)
        completed = subprocess.run(
            invocation(["--token-ids", json.dumps(ids)]),
            check=True,
            capture_output=True,
            text=True,
            timeout=CLI_TIMEOUT_S,
        )
        actual = json.loads(completed.stdout)
        record_evidence("native", actual)
        inputs = torch.tensor([ids])
        with torch.inference_mode():
            expected = reference(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False
            ).last_hidden_state.numpy()[0]
        record_evidence("reference", {"values": expected})
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        assert np.isfinite(native).all()
        if "min_row_cosine" in case:
            cosine = (native * expected).sum(-1) / (
                np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
            )
            record_evidence(
                "comparison",
                {"input_ids": len(ids), "min_row_cosine": float(cosine.min())},
            )
            assert cosine.min() >= case["min_row_cosine"]
            if ids == prompt:
                divergence, agreement = _next_token_agreement(
                    native,
                    expected,
                    reference.embed_tokens.weight.detach().float(),
                    reference.config.logits_scaling,
                )
                record_evidence(
                    "comparison",
                    {"prompt_tokens": len(ids), "mean_kl": divergence, "top1": agreement},
                )
                assert divergence <= case["max_mean_kl"]
                assert agreement >= case["min_top1"]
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
        ["--token-ids", "[100352]"],
        ["--token-ids", json.dumps([2] * 193)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(
            invocation(arguments), capture_output=True, text=True, timeout=CLI_TIMEOUT_S
        )
        record_evidence(
            "negative_control",
            {
                "arguments": arguments,
                "returncode": rejected.returncode,
                "stderr": rejected.stderr,
            },
        )
        assert rejected.returncode != 0
