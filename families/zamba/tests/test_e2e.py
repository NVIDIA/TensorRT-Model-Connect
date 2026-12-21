# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Zamba-7B-v1 text continuation E2E through the C and C++ public SDKs."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from tools.e2e_evidence import evidence_stage, record_evidence


ROOT = Path(__file__).parent
MANIFEST = json.loads((ROOT / "manifests/zamba-7b-v1.json").read_text(encoding="utf-8"))
CASE = MANIFEST["testcases"][0]


def _require_selected(case_name: str, request) -> None:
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
        pytest.skip("Zamba E2E has no explicit selection")
    if model_filters and not model_filters & {MANIFEST["family"], MANIFEST["name"], case_name}:
        pytest.skip(f"{case_name} was not selected")
    if testcase_filters and case_name not in testcase_filters:
        collected = {
            str(params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in (params := getattr(getattr(item, "callspec", None), "params", {}))
        }
        own_names = {MANIFEST["family"], MANIFEST["name"], case_name}
        if not (testcase_filters & collected) or (model_filters and model_filters <= own_names):
            pytest.fail(
                f"Requested testcase does not match any selected E2E case: {testcase_filters}"
            )
        pytest.skip(f"{case_name} was not selected")


def _native_dir() -> Path:
    raw = os.environ.get("TRTMC_NATIVE_BUILD_DIR") or os.environ.get("TRTMC_RUNTIME_ROOT")
    assert raw, "selected Zamba E2E requires TRTMC_NATIVE_BUILD_DIR or TRTMC_RUNTIME_ROOT"
    build_dir = Path(raw)
    assert build_dir.is_dir(), build_dir
    return build_dir


def _run_json(command: list[str]) -> dict:
    run = subprocess.run(command, capture_output=True, text=True, timeout=1800, check=False)
    assert run.returncode == 0, run.stderr + run.stdout
    # Split on ASCII LF only; Python str.splitlines() also splits on U+2028/U+2029 inside JSON strings.
    return json.loads(run.stdout.strip().split("\n")[-1])


def _reference(directory: Path, prompt: str, count: int) -> tuple[list[int], str, list[int]]:
    import gc

    import torch
    from tokenizers import Tokenizer
    from transformers import AutoConfig, AutoTokenizer, ZambaForCausalLM

    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = None
    inputs = None
    output = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        raw_tok = Tokenizer.from_file(str(directory / "tokenizer.json"))
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        prompt_ids = inputs.input_ids[0].tolist()
        # Verify AutoTokenizer matches tokenizer.json directly (Transformers 5 parity check).
        assert prompt_ids == raw_tok.encode(prompt, add_special_tokens=True).ids

        config = AutoConfig.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        config.use_mamba_kernels = False
        model = (
            ZambaForCausalLM.from_pretrained(
                directory,
                config=config,
                local_files_only=True,
                dtype=torch.bfloat16,
                attn_implementation="eager",
                trust_remote_code=False,
            )
            .to("cuda")
            .eval()
        )
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=count,
                eos_token_id=model.config.eos_token_id,
                pad_token_id=model.config.pad_token_id,
            )
        ids = output[0, inputs.input_ids.shape[1] :].tolist()
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        assert text == raw_tok.decode(ids, skip_special_tokens=True)
        return ids, text, prompt_ids
    finally:
        del output, inputs, model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32


@pytest.mark.parametrize("case_name", [CASE["name"]])
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    _require_selected(case_name, request)

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download

    from tensorrt_model_connect import BuildRequest, build
    from tensorrt_model_connect.model_support import load_model_metadata, resolve_family

    assert MANIFEST["trust_remote_code"] is False
    assert torch.cuda.is_available(), "Zamba E2E requires a CUDA GPU"
    native_dir = _native_dir()
    runtime = Path(os.environ.get("TRTMC_RUNTIME_ROOT", native_dir))
    assert (runtime / "libtrtmc_model_zamba.so").is_file()
    assert (runtime / "libtrtmc_backend_trt.so").is_file()

    with evidence_stage("checkpoint"):
        checkpoint = Path(
            snapshot_download(
                repo_id=MANIFEST["hf_id"],
                revision=MANIFEST["hf_revision"],
                local_files_only=True,
                allow_patterns=["*.json", "*.safetensors"],
            )
        )
        assert resolve_family(load_model_metadata(checkpoint))[0] == "zamba"
    record_evidence("checkpoint", {"id": MANIFEST["hf_id"], "revision": MANIFEST["hf_revision"]})

    fixture = ROOT / "data" / CASE["input_fixture"]
    prompt = fixture.read_bytes().decode("utf-8")
    count = CASE["max_new_tokens"]
    bundle = tmp_path / MANIFEST["bundle"]
    with evidence_stage("build"):
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=bundle,
                family=MANIFEST["family"],
                task=MANIFEST["task"],
                precision=MANIFEST["precision"],
                max_sequence_length=MANIFEST["max_sequence_length"],
                tensor_parallel_size=MANIFEST["tensor_parallel_size"],
            )
        )

    with evidence_stage("reference"):
        reference_ids, reference_text, prompt_ids = _reference(checkpoint, prompt, count)
    token_file = tmp_path / "prompt_ids.bin"
    np.asarray(prompt_ids, dtype=np.int32).tofile(token_file)
    record_evidence(
        "inputs",
        {
            "prompt": prompt,
            "prompt_file": fixture,
            "prompt_token_ids": prompt_ids,
            "prompt_tokens_file": token_file,
        },
    )

    config = f"max_new_tokens={count}"
    cpp = [
        str(native_dir / "test_zamba_sdk_cpp"),
        str(bundle),
        str(runtime),
        "text-file",
        str(fixture),
        config,
    ]
    c = [
        str(native_dir / "test_zamba_sdk_c"),
        str(bundle),
        str(runtime),
        "tokens",
        str(token_file),
        config,
    ]
    with evidence_stage("runtime"):
        record_evidence("commands", {"argv": cpp})
        native_text_result = _run_json(cpp)
        record_evidence("commands", {"argv": c})
        native_token_result = _run_json(c)

    record_evidence("native", native_text_result)
    record_evidence("native_token_sdk", native_token_result)
    record_evidence(
        "reference",
        {
            "mode": "hf_transformers",
            "reference_ids": reference_ids,
            "reference_text": reference_text,
        },
    )
    record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
    reference_path = tmp_path / "transformers-reference.json"
    reference_path.write_text(
        json.dumps({"token_ids": reference_ids, "text": reference_text}), encoding="utf-8"
    )
    for sdk, result in (
        ("C++ text input", native_text_result),
        ("C token input", native_token_result),
    ):
        path = tmp_path / ("native-text.json" if sdk.startswith("C++") else "native-tokens.json")
        path.write_text(json.dumps(result), encoding="utf-8")
        comparisons = (
            ("token_ids", result["token_ids"] == reference_ids),
            ("decoded_text", result["text"] == reference_text),
        )
        record_evidence(
            "reference_comparison",
            {
                "label": sdk,
                "scope": "independent_reference",
                "enforced": True,
                "native": path,
                "reference": reference_path,
                "checks": [
                    {
                        "name": name,
                        "label": label,
                        "scope": "independent_reference",
                        "actual": int(matches),
                        "operator": "==",
                        "expected": 1,
                        "passed": matches,
                    }
                    for (name, matches), label in zip(
                        comparisons, ("Exact token IDs", "Exact decoded text"), strict=True
                    )
                ],
            },
        )
    with evidence_stage("comparison"):
        assert native_text_result["token_ids"] == reference_ids
        assert native_text_result["text"] == reference_text
        assert native_token_result["token_ids"] == reference_ids
        assert native_token_result["text"] == reference_text
