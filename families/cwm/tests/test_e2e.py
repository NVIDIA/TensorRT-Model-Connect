# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare native CWM generation with the Transformers reference."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence

MANIFEST = json.loads((Path(__file__).parent / "manifests/cwm-32b-greedy.json").read_text())
CASE = MANIFEST["testcases"][0]
REDUCED = json.loads((Path(__file__).parent / "manifests/cwm-reduced-greedy.json").read_text())



def _runtime():
    import torch

    assert torch.cuda.is_available(), "CWM runtime tests require CUDA"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    consumer = native / "test_cwm_sdk_cpp"
    if not consumer.is_file():
        subprocess.run(
            ["cmake", "--build", str(native), "--target", "test_cwm_sdk_cpp"],
            check=True,
            timeout=600,
        )
    assert (runtime / "libtrtmc_model_cwm.so").is_file(), runtime
    assert (runtime / "libtrtmc_backend_trt.so").is_file(), runtime
    return runtime, consumer


def _reference(model, prefixes, limit):
    import torch

    eos_ids = model.config.eos_token_id
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids]
    outputs = []
    with torch.inference_mode():
        for prefix in prefixes:
            ids = list(prefix)
            generated = []
            for _ in range(limit):
                scores = model(torch.tensor([ids]), use_cache=False).logits[0, -1]
                assert torch.isfinite(scores).all()
                token = int(scores.argmax())
                generated.append(token)
                if token in eos_ids:
                    break
                ids.append(token)
            outputs.append(generated)
    return outputs


def _run_native(directory, tmp_path, prefixes, limit, length, manifest):
    from tensorrt_model_connect import BuildRequest, build

    runtime, consumer = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(directory, bundle, manifest["family"], manifest["task"],
                           manifest["precision"], tensor_parallel_size=manifest["tensor_parallel_size"],
                           max_sequence_length=length))
    outputs = []
    with evidence_stage("native"):
        for index, ids in enumerate(prefixes):
            request = tmp_path / f"request-{index}.json"
            response = tmp_path / f"response-{index}.json"
            request.write_text(json.dumps({"input_ids": ids, "max_new_tokens": limit}))
            command = [str(consumer), str(bundle), str(runtime), str(request), str(response)]
            record_evidence(f"native_command_{index}", command)
            result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
            assert result.returncode == 0, result.stderr
            outputs.append(json.loads(response.read_text()))
    return outputs


@pytest.mark.skipif("TRTMC_RUNTIME_ROOT" not in os.environ, reason="requires a built native runtime")
@pytest.mark.parametrize("case_name", [REDUCED["testcases"][0]["name"]])
def test_reduced_checkpoint_e2e(case_name, tmp_path):
    import torch
    from transformers import CwmConfig, CwmForCausalLM

    config = CwmConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=32,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        sliding_window=2,
        layer_types=["full_attention", "sliding_attention"],
        bos_token_id=1,
        eos_token_id=[62, 63],
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(947)
        model = CwmForCausalLM(config).to(torch.bfloat16).float().eval()
    prefixes = [[1, 4, 7, 11, 15], [1, 8, 12, 19], [1]]
    eos_token = _reference(model, prefixes[1:2], 2)[0][-1]
    config.eos_token_id.append(eos_token)
    model.generation_config.eos_token_id = config.eos_token_id
    expected = _reference(model, prefixes, 3)
    assert len({tuple(ids) for ids in expected}) == len(prefixes)
    assert len(expected[0]) == 3 and len(expected[1]) < 3 and expected[1][-1] == eos_token
    directory = tmp_path / "checkpoint"
    model.to(torch.bfloat16).save_pretrained(directory, max_shard_size="10KB")
    record_evidence("inputs", {"case": case_name, "token_ids": prefixes, "max_new_tokens": 3})
    record_evidence("reference", expected)
    actual = _run_native(directory, tmp_path, prefixes, 3, 8, REDUCED)
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert actual == expected


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_official_checkpoint_e2e(case_name, request, tmp_path):
    selected = {
        name.strip()
        for flag in ("--e2e-model", "--e2e-testcase")
        for value in request.config.getoption(flag)
        for name in value.split(",")
        if name.strip()
    }
    if listing := request.config.getoption("--e2e-models-file"):
        selected.update(Path(listing).read_text().splitlines())
    if not ({"cwm", case_name} & selected):
        pytest.skip("select the gated CWM checkpoint explicitly")
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, CwmForCausalLM

    with evidence_stage("checkpoint"):
        directory = Path(
            snapshot_download(
                repo_id=MANIFEST["hf_id"],
                revision=MANIFEST["hf_revision"],
                allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
            )
        )
        record_evidence("checkpoint", {"hf_id": MANIFEST["hf_id"], "hf_revision": MANIFEST["hf_revision"]})
    tokenizer = AutoTokenizer.from_pretrained(directory, trust_remote_code=False)
    prefixes = [tokenizer.encode(prompt) for prompt in CASE["prompts"]]
    record_evidence("inputs", {"manifest": MANIFEST, "case": CASE, "token_ids": prefixes})
    with evidence_stage("reference"):
        model = CwmForCausalLM.from_pretrained(
            directory, dtype=torch.float32, attn_implementation="eager", use_safetensors=True
        ).eval()
        expected = _reference(model, prefixes, CASE["max_new_tokens"])
        del model
        record_evidence("reference", expected)
    actual = _run_native(directory, tmp_path, prefixes, CASE["max_new_tokens"], MANIFEST["max_sequence_length"], MANIFEST)
    record_evidence("native", actual)
    with evidence_stage("compare"):
        assert all(expected)
        assert actual == expected
