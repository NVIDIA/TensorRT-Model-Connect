# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned tiny-DBRX text continuation through the public C and C++ SDKs and CLI."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent


def _load_cases() -> dict[str, tuple[dict, dict]]:
    cases: dict[str, tuple[dict, dict]] = {}
    for path in sorted((ROOT / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        for case in manifest["testcases"]:
            name = str(case["name"])
            if name in cases:
                raise ValueError(f"Duplicate DBRX E2E testcase name: {name}")
            cases[name] = (manifest, case)
    if not cases:
        raise ValueError("DBRX requires at least one E2E manifest testcase")
    return cases


CASES = _load_cases()


def _require_selected(case_name, manifest, request):
    config = request.config
    testcase_filters = {
        item.strip()
        for value in config.getoption("--e2e-testcase") or ()
        for item in value.split(",")
        if item.strip()
    }
    model_filters = {
        item.strip()
        for value in config.getoption("--e2e-model") or ()
        for item in value.split(",")
        if item.strip()
    }
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not model_filters and not testcase_filters and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("DBRX E2E has no explicit selection")
    family_matches = {
        name
        for name, (m, _) in CASES.items()
        if not model_filters or bool(model_filters & {m["family"], m["name"], name})
    }
    if model_filters and not family_matches:
        pytest.skip(f"{case_name} was not selected")
    if model_filters and not (model_filters & {manifest["family"], manifest["name"], case_name}):
        pytest.skip(f"{case_name} was not selected")
    if testcase_filters:
        collected = {
            str(params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        if model_filters and not (testcase_filters & family_matches):
            pytest.fail(
                f"Requested testcase does not match any selected DBRX E2E case: {testcase_filters}"
            )
        if not model_filters and not (testcase_filters & collected):
            pytest.fail(
                f"Requested testcase does not match any selected E2E case: {testcase_filters}"
            )
        if case_name not in testcase_filters:
            pytest.skip(f"{case_name} was not selected")


def _native_dir():
    raw = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    assert raw, "selected DBRX E2E requires TRTMC_NATIVE_BUILD_DIR"
    build_dir = Path(raw)
    assert build_dir.is_dir(), build_dir
    return build_dir


def _reference(directory: Path, prompt: str, count: int):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    cfg = AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    # Upstream transformers 5.2.0 omitted syncing ffn_config.hidden_size and attn_config.rope_theta
    # and inverted DbrxExpertGLU matmul transposes (fixed in transformers main).
    cfg.ffn_config.hidden_size = cfg.d_model
    cfg.rope_parameters = {"rope_type": "default", "rope_theta": float(cfg.attn_config.rope_theta)}

    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
    model = (
        AutoModelForCausalLM.from_pretrained(
            directory,
            config=cfg,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
            trust_remote_code=False,
        )
        .to("cuda")
        .eval()
    )
    for block in model.transformer.blocks:
        mlp = block.ffn.experts.mlp

        def _expert_forward(x, expert_w1, expert_v1, expert_w2, act=mlp.activation_fn):
            gate_proj = act(x.matmul(expert_w1.T))
            up_proj = x.matmul(expert_v1.T)
            return (gate_proj * up_proj).matmul(expert_w2)

        mlp.forward = _expert_forward

    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=count)
    ids = output[0, inputs.input_ids.shape[1] :].tolist()
    return ids, tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def _run_json(command):
    run = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
    assert run.returncode == 0, run.stderr + run.stdout
    return json.loads(run.stdout)


@pytest.mark.parametrize("case_name", list(CASES))
def test_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    _require_selected(case_name, manifest, request)

    import torch
    from huggingface_hub import snapshot_download

    from tensorrt_model_connect import BuildRequest, build

    assert manifest["trust_remote_code"] is False
    assert torch.cuda.is_available(), "selected DBRX E2E requires CUDA"
    build_dir = _native_dir()
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    assert runtime.is_dir()
    sdk_cpp = build_dir / "test_dbrx_sdk_cpp"
    sdk_c = build_dir / "test_dbrx_sdk_c"
    assert sdk_cpp.is_file(), f"Build the test_dbrx_sdk_cpp CMake target: {sdk_cpp}"
    assert sdk_c.is_file(), f"Build the test_dbrx_sdk_c CMake target: {sdk_c}"

    with evidence_stage("checkpoint"):
        directory = Path(
            snapshot_download(
                repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True
            )
        )
    record_evidence("checkpoint", {"id": manifest["hf_id"], "revision": manifest["hf_revision"]})
    prompt_path = ROOT / "data" / case["input_fixture"]
    prompt = json.loads(prompt_path.read_text(encoding="utf-8"))["prompt"]
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_file": prompt_path,
            "max_new_tokens": case["max_new_tokens"],
        },
    )

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=directory,
                output_path=bundle,
                family=manifest["family"],
                task=manifest["task"],
                precision=manifest["precision"],
                max_sequence_length=manifest["max_sequence_length"],
                tensor_parallel_size=manifest["tensor_parallel_size"],
            )
        )
    trtmc_bin = os.environ.get("TRTMC_BINARY")
    if trtmc_bin and Path(trtmc_bin).is_file():
        inspect = subprocess.run(
            [trtmc_bin, "inspect", str(bundle)], capture_output=True, text=True, check=False
        )
        assert inspect.returncode == 0, inspect.stderr + inspect.stdout
        assert "dbrx" in inspect.stdout

    max_new = f"max_new_tokens={case['max_new_tokens']}"
    with evidence_stage("runtime"):
        native_cpp = _run_json([str(sdk_cpp), str(bundle), str(runtime), "text", prompt, max_new])
        native_c = _run_json([str(sdk_c), str(bundle), str(runtime), "text", prompt, max_new])

    with evidence_stage("reference"):
        reference_ids, reference_text = _reference(directory, prompt, case["max_new_tokens"])

    record_evidence("native", native_cpp)
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "reference_ids": reference_ids,
            "reference_text": reference_text,
        },
    )
    record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
    native_path, reference_path = tmp_path / "native.json", tmp_path / "reference.json"
    native_ids, native_text = native_cpp["token_ids"], native_cpp["text"]
    native_path.write_text(json.dumps(native_cpp, ensure_ascii=False), encoding="utf-8")
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}, ensure_ascii=False),
        encoding="utf-8",
    )
    comparisons = [
        {
            "label": label,
            "name": key,
            "scope": "independent_reference",
            "actual": int(actual == expected),
            "operator": "==",
            "expected": 1,
            "passed": actual == expected,
        }
        for label, key, actual, expected in (
            ("Exact generated token IDs", "token_ids", native_ids, reference_ids),
            ("Exact decoded text", "text", native_text, reference_text),
        )
    ] + [
        {
            "label": "C SDK matches C++ SDK",
            "name": "c_cpp_sdk_parity",
            "scope": "contract",
            "actual": int(
                native_c["token_ids"] == native_cpp["token_ids"]
                and native_c["text"] == native_cpp["text"]
            ),
            "operator": "==",
            "expected": 1,
            "passed": (
                native_c["token_ids"] == native_cpp["token_ids"]
                and native_c["text"] == native_cpp["text"]
            ),
        }
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": comparisons,
        },
    )
    with evidence_stage("comparison"):
        assert native_c["token_ids"] == native_cpp["token_ids"]
        assert native_c["text"] == native_cpp["text"]
        assert reference_text.strip(), "The reference completion must contain visible text"
        assert native_ids == reference_ids
        assert native_text == reference_text
