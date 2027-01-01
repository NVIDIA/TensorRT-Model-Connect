# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact token IDs -> bundle -> native dynamic encoder -> reference features.

The FP32 bundle must match the FP32 reference within ``atol=0.001`` and
``rtol=0.0001``. A testcase with a ``tolerance`` (fp16 or quantized bundles)
bounds the relative L2 error of each request and the cosine of each token row
against the same FP32 reference instead.
"""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence

FAMILY = "kolors"
TASKS = frozenset({"text_to_token_features"})
MANIFESTS = [
    json.loads(path.read_text())
    for path in sorted((Path(__file__).parent / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}
# The first request reads and deserializes the complete FP32 engine.
BUNDLE_RUN_TIMEOUT_SECONDS = 600


def _run_bundle(command):
    record_evidence("commands", {"argv": command, "timeout_seconds": BUNDLE_RUN_TIMEOUT_SECONDS})
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True, timeout=BUNDLE_RUN_TIMEOUT_SECONDS
    )
    return json.loads(completed.stdout)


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


@pytest.mark.parametrize("case_name", list(CASES))
def test_official_checkpoint_e2e(pytestconfig, tmp_path, case_name):
    if not _selected(pytestconfig, case_name):
        pytest.skip("select kolors with an explicit E2E selector")
    import torch
    from diffusers.pipelines.kolors.text_encoder import ChatGLMConfig, ChatGLMModel
    from safetensors import safe_open

    manifest, case = CASES[case_name]
    tolerance = case.get("tolerance")
    record_evidence("inputs", {"manifest": manifest, "case_name": case_name})
    model_dir = os.environ.get("TRTMC_KOLORS_MODEL_DIR")
    if not model_dir:
        from huggingface_hub import snapshot_download

        model_dir = snapshot_download(
            manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
        )
    binary = Path(os.environ["TRTMC_BINARY"])
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert (runtime / "libtrtmc_model_kolors.so").is_file()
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
    component = Path(model_dir) / "text_encoder"
    cfg = ChatGLMConfig.from_pretrained(component)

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

    requests = [list(ids) for ids in case["inputs"].get("token_id_batches", [])]
    if not requests:
        for length in (1, 5, 13, 32, 64, 5):
            ids = [int((index * 71 + 2) % cfg.vocab_size) for index in range(length)]
            if length > 1:
                ids[1] = 0  # All supplied IDs are valid; zero is not implicitly masked.
            requests.append(ids)
    record_evidence("inputs", {"token_id_batches": requests})

    def run_cli(ids):
        result = _run_bundle(invocation(["--token-ids", json.dumps(ids)]))
        assert result["axes"] == ["token", "feature"]
        return result

    if native_build := os.environ.get("TRTMC_NATIVE_BUILD_DIR"):
        consumer = Path(native_build) / "test_kolors_sdk_cpp"
        assert consumer.is_file(), f"Missing Kolors C++ SDK consumer at {consumer}"
        request_file = tmp_path / "token_ids.json"
        request_file.write_text(json.dumps(requests), encoding="utf-8")
        # Exercise every shape on one model so subsequent requests reuse the loaded engine.
        results = _run_bundle([str(consumer), str(bundle), str(runtime), str(request_file)])
        cli = run_cli(requests[0])
        assert cli["shape"] == results[0]["shape"] and cli["tokens"] == results[0]["tokens"]
        np.testing.assert_allclose(cli["values"], results[0]["values"], atol=1e-6, rtol=1e-6)
    else:
        results = [run_cli(ids) for ids in requests]

    native_results = []
    for ids, actual in zip(requests, results, strict=True):
        length = len(ids)
        assert actual["shape"] == [length, 4096]
        native = np.asarray(actual["values"], dtype=np.float32).reshape(length, 4096)
        record_evidence("native", native)
        assert np.isfinite(native).all()
        assert [token["token_id"] for token in actual["tokens"]] == ids
        assert [token["token_index"] for token in actual["tokens"]] == list(range(length))
        assert all(
            token["input_index"] == 0 and token["byte_offsets"] is None
            for token in actual["tokens"]
        )
        native_results.append((ids, native))
    count_error = "kolors token count is outside the built sequence profile"
    vocab_error = "kolors token ID is outside the checkpoint vocabulary"
    for arguments, message in (
        (["--token-ids", "[]"], count_error),
        (["--token-ids", "[-1]"], vocab_error),
        (["--token-ids", json.dumps([cfg.vocab_size])], vocab_error),
        (["--token-ids", json.dumps([2] * 65)], count_error),
        (["--text", "no tokenizer assets"], "kolors checkpoint has no tokenizer; provide token IDs"),
    ):
        rejected = subprocess.run(invocation(arguments), capture_output=True, text=True, timeout=60)
        assert rejected.returncode != 0
        assert message in rejected.stderr

    torch.set_num_threads(4)
    reference = ChatGLMModel(cfg, empty_init=True)
    index = json.loads((component / "model.safetensors.index.fp16.json").read_text())["weight_map"]
    state = {}
    for shard in sorted(set(index.values())):
        with safe_open(str(component / shard), framework="pt", device="cpu") as stream:
            for name, owner in index.items():
                if owner == shard:
                    state[name] = stream.get_tensor(name).float()
    reference.load_state_dict(state, strict=True)
    del state
    reference.eval()

    for ids, native in native_results:
        inputs = torch.tensor([ids])
        with torch.inference_mode():
            hidden = reference(
                input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False
            ).last_hidden_state.numpy()
        # Diffusers uses [sequence, batch, hidden]. The CLI returns [token, feature].
        assert hidden.shape == (len(ids), 1, 4096)
        expected = hidden[:, 0, :]
        record_evidence("native", native)
        record_evidence("reference", expected)
        assert np.isfinite(expected).all()
        if tolerance is None:
            np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
            continue
        relative = float(np.linalg.norm(native - expected) / np.linalg.norm(expected))
        cosine = (native * expected).sum(-1) / (
            np.linalg.norm(native, axis=-1) * np.linalg.norm(expected, axis=-1)
        )
        record_evidence(
            "compare",
            {"relative_l2": relative, "min_token_cosine": float(cosine.min()), "bounds": tolerance},
        )
        assert relative <= tolerance["max_relative_l2"], relative
        assert cosine.min() >= tolerance["min_token_cosine"], float(cosine.min())
