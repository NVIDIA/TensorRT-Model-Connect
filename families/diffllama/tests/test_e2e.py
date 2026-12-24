# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features.

The float32 case compares every feature with ``atol=0.001, rtol=0.0001``. A case with
``max_relative_error`` (the fp16 and FP8 builds) bounds, per position, the L2 error of the
native features relative to the reference features, and bounds the KL divergence between
the next-token distributions of the two through the checkpoint's tied embedding
(``max_logit_kl``, mean over positions). Measured on B200 and B300 (TensorRT 11.5), worst
case over the requests below:

- fp16 (bounds 0.02, 2e-4): relative error 0.0034 to 0.0062, KL at most 2.2e-5.
- FP8 (bounds 0.2, 0.02): relative error 0.104 to 0.110, KL at most 0.0061. Builds with
  activation scales x0.3 give a relative error of 0.39 to 0.41 (KL up to 0.11) and x0.1
  give 0.92 to 1.02; both fail.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "diffllama"
TASKS = frozenset({"text_to_token_features"})
MANIFEST_ROOT = Path(__file__).parent / "manifests"


def _case_index():
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text())
        assert manifest["family"] == FAMILY and manifest["task"] in TASKS
        for case in manifest["testcases"]:
            assert case["name"] not in result
            result[case["name"]] = (manifest, case)
    return result


CASES = _case_index()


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


@pytest.mark.parametrize("case_name", sorted(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    manifest, case = CASES[case_name]
    if not _selected(pytestconfig, case_name, manifest["name"]):
        pytest.skip("select diffllama with an explicit E2E selector")
    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    import torch
    from transformers import DiffLlamaForCausalLM

    model_dir = os.environ.get("TRTMC_DIFFLLAMA_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_diffllama.so").is_file()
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
    reference, loading = DiffLlamaForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
    )
    assert not loading["missing_keys"]
    assert not loading["mismatched_keys"]
    embedding = reference.get_input_embeddings().weight.detach()
    reference = reference.eval().model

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
                input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False
            ).last_hidden_state.numpy()[0]
        record_evidence("reference", expected)
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], dtype=np.float32).reshape(expected.shape)
        record_evidence("native", native)
        assert np.isfinite(native).all()
        if "max_relative_error" in case:
            error = np.linalg.norm(native - expected, axis=-1) / np.linalg.norm(expected, axis=-1)
            with torch.inference_mode():
                p = torch.log_softmax(
                    torch.from_numpy(expected).double() @ embedding.double().T, -1
                )
                q = torch.log_softmax(torch.from_numpy(native).double() @ embedding.double().T, -1)
                kl = float((p.exp() * (p - q)).sum(-1).mean())
            print(
                f"diffllama {case_name} length {length}: relative error {error.max():.4g}, "
                f"logit KL {kl:.4g}"
            )
            assert error.max() <= case["max_relative_error"]
            assert kl <= case["max_logit_kl"]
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
        ["--token-ids", "[128256]"],
        ["--token-ids", json.dumps([2] * 65)],
        ["--text", "pretokenized IDs are required"],
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
