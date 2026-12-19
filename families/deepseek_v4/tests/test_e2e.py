# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build DeepSeek-V4-Flash-0731 and compare native text continuation with Transformers."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence

_MANIFEST = json.loads((Path(__file__).parent / "manifests/deepseek-v4-flash-0731.json").read_text())
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _selection(config, key: str) -> set[str]:
    return {
        item.strip()
        for values in config.getoption(key, default=[]) or []
        for item in str(values).split(",")
        if item.strip()
    }


def _require_selected(case_name: str, request) -> None:
    models = _selection(request.config, "--e2e-model")
    models_file = request.config.getoption("--e2e-models-file", default=None)
    if models_file:
        models.update(
            name
            for line in Path(models_file).read_text().splitlines()
            if (name := line.split("#", 1)[0].strip())
        )
    testcases = _selection(request.config, "--e2e-testcase")
    if not models and not testcases and os.environ.get("TRTMC_E2E") != "1":
        pytest.skip("select a DeepSeek-V4 E2E case")
    family_ids = {_MANIFEST["family"], _MANIFEST["name"]}
    model_cases = set(_CASES) if family_ids & models else set(_CASES) & models
    if models and not model_cases:
        pytest.skip("another family was selected")
    if testcases:
        collected = {
            getattr(getattr(item, "callspec", None), "params", {}).get("case_name")
            for item in request.session.items
            if re.fullmatch(r"test_.*e2e", getattr(item, "originalname", "") or "")
        }
        if (models and not model_cases & testcases) or (not models and not testcases & collected):
            pytest.fail(f"--e2e-testcase {sorted(testcases)} matches no selected case")
        if case_name not in testcases:
            pytest.skip("another case was selected")
    if models and case_name not in model_cases:
        pytest.skip("another case was selected")


@pytest.fixture(scope="session")
def bundles(tmp_path_factory):
    return tmp_path_factory.mktemp("deepseek-v4-bundles")


def _checkpoint() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            _MANIFEST["hf_id"], revision=_MANIFEST["hf_revision"], local_files_only=True
        )
    )


def _bundle(path: Path, checkpoint: Path) -> Path:
    output = path / _MANIFEST["bundle"]
    if not output.is_file():
        build(
            BuildRequest(
                model_dir=checkpoint,
                output_path=output,
                family=_MANIFEST["family"],
                task=_MANIFEST["task"],
                precision=_MANIFEST["precision"],
                max_sequence_length=_MANIFEST["max_sequence_length"],
                tensor_parallel_size=_MANIFEST["tensor_parallel_size"],
            )
        )
    assert output.is_file() and output.stat().st_size > 0
    return output


def _native(bundle: Path, prompt: str, max_new: int) -> dict:
    binary = os.environ["TRTMC_BINARY"]
    runtime = os.environ["TRTMC_RUNTIME_ROOT"]
    res = subprocess.run(
        [
            binary,
            "run",
            str(bundle),
            "--runtime-root",
            runtime,
            "--task",
            _MANIFEST["task"],
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(max_new),
            "--top-k",
            "1",
            "--temperature",
            "0.0",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=3600,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    return json.loads(res.stdout)


_REFERENCE_HELPER = r"""
import json, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, GenerationConfig
from transformers.integrations.finegrained_fp8 import (
    FP8Experts, FP8GroupedLinear, FP8Linear, Fp8Dequantize,
)

checkpoint = Path(sys.argv[1])
prompt = sys.argv[2]
max_new = int(sys.argv[3])
out_path = Path(sys.argv[4])

tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
prompt_ids = tokenizer.encode(prompt, add_special_tokens=True).ids
gen_cfg = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
stop_ids = gen_cfg.get("eos_token_id", 1)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint,
    local_files_only=True,
    trust_remote_code=False,
    dtype=torch.bfloat16,
    device_map="cuda",
).eval()

deq = Fp8Dequantize(hf_quantizer=None)

def _linear_fwd(self, x):
    w = deq._dequantize_one(self.weight, self.weight_scale_inv, output_dtype=x.dtype)
    return F.linear(x, w, self.bias)

def _grouped_fwd(self, x):
    w = deq._dequantize_one(self.weight, self.weight_scale_inv, output_dtype=x.dtype)
    w = w.reshape(self.n_groups, -1, x.shape[-1])
    y = torch.einsum("...gi,goi->...go", x, w)
    if getattr(self, "bias", None) is not None:
        y = y + self.bias.reshape(self.n_groups, -1)
    return y

def _expert_linear(self, x, weight, weight_scale_inv, activation_scale=None):
    w = deq._dequantize_one(weight, weight_scale_inv, output_dtype=x.dtype)
    return F.linear(x, w, None)

model.set_experts_implementation("eager")
for module in model.modules():
    if isinstance(module, FP8GroupedLinear):
        module.forward = _grouped_fwd.__get__(module, FP8GroupedLinear)
    elif isinstance(module, FP8Linear):
        module.forward = _linear_fwd.__get__(module, FP8Linear)
    elif isinstance(module, FP8Experts):
        module.linear = _expert_linear.__get__(module, FP8Experts)

ids = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
with torch.inference_mode():
    result = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        generation_config=GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new,
            eos_token_id=stop_ids,
            pad_token_id=stop_ids if isinstance(stop_ids, int) else stop_ids[0],
        ),
    )
output_ids = result[0, len(prompt_ids):].tolist()
out_path.write_text(json.dumps({
    "reference_ids": output_ids,
    "reference_text": tokenizer.decode(output_ids, skip_special_tokens=True),
    "prompt_ids": prompt_ids,
}), encoding="utf-8")
"""


def _reference(
    checkpoint: Path, prompt: str, max_new: int, tmp_path: Path
) -> tuple[list[int], str, list[int]]:
    """Run the Transformers reference in an isolated subprocess so all GPU VRAM is reclaimed."""
    out_path = tmp_path / "reference_out.json"
    res = subprocess.run(
        [sys.executable, "-B", "-c", _REFERENCE_HELPER, str(checkpoint), prompt, str(max_new), str(out_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=3600,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    data = json.loads(out_path.read_text(encoding="utf-8"))
    return data["reference_ids"], data["reference_text"], data["prompt_ids"]


def _answer_before_stop(
    token_ids: list[int], checkpoint: Path, stop_ids: set[int]
) -> str:
    from tokenizers import Tokenizer

    prefix: list[int] = []
    for tid in token_ids:
        if tid in stop_ids:
            break
        prefix.append(tid)
    tok = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    return tok.decode(prefix, skip_special_tokens=True).strip().casefold()


def _stop_ids(checkpoint: Path) -> set[int]:
    gen_cfg = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    if "eos_token_id" not in gen_cfg:
        raise ValueError("generation_config.json must define eos_token_id")
    raw = gen_cfg["eos_token_id"]
    return {int(raw)} if isinstance(raw, int) else {int(v) for v in raw}


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("case_name", list(_CASES))
def test_e2e(case_name: str, bundles: Path, request, tmp_path: Path) -> None:
    _require_selected(case_name, request)
    case = _CASES[case_name]
    prompt = case["prompt"]
    max_new = case["max_new_tokens"]
    expected_answer = case["expected_answer"]
    checkpoint = _checkpoint()

    record_evidence("inputs", {"prompt": prompt, "max_new_tokens": max_new})
    record_evidence(
        "checkpoint",
        {
            "hf_id": _MANIFEST["hf_id"],
            "hf_revision": _MANIFEST["hf_revision"],
            "precision": _MANIFEST["precision"],
        },
    )
    with evidence_stage("build"):
        bundle = _bundle(bundles, checkpoint)
    record_evidence("bundle", {"path": str(bundle), "manifest": _MANIFEST})

    with evidence_stage("native"):
        native = _native(bundle, prompt, max_new)
    native_ids = native["token_ids"]
    native_text = native["text"]
    record_evidence("native", {"token_ids": native_ids, "text": native_text})
    mark_loaded()

    with evidence_stage("reference"):
        reference_ids, reference_text, prompt_ids = _reference(checkpoint, prompt, max_new, tmp_path)
    record_evidence(
        "reference",
        {"reference_ids": reference_ids, "reference_text": reference_text, "prompt_ids": prompt_ids},
    )

    native_file = tmp_path / "native.txt"
    reference_file = tmp_path / "reference.txt"
    native_file.write_text(native_text, encoding="utf-8")
    reference_file.write_text(reference_text, encoding="utf-8")
    stop_ids = _stop_ids(checkpoint)
    native_answer = _answer_before_stop(native_ids, checkpoint, stop_ids)
    reference_answer = _answer_before_stop(reference_ids, checkpoint, stop_ids)
    exact_ids = native_ids == reference_ids
    exact_text = native_text == reference_text
    exact_answer = (
        native_answer == expected_answer.casefold()
        and reference_answer == expected_answer.casefold()
    )
    record_evidence(
        "reference_comparison",
        {
            "label": "Greedy continuation",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": "token_ids_equal",
                    "label": "Greedy token IDs match Transformers reference",
                    "scope": "independent_reference",
                    "actual": int(exact_ids),
                    "operator": "==",
                    "expected": 1,
                    "passed": exact_ids,
                },
                {
                    "name": "text_equal",
                    "label": "Decoded continuation matches Transformers reference",
                    "scope": "independent_reference",
                    "actual": int(exact_text),
                    "operator": "==",
                    "expected": 1,
                    "passed": exact_text,
                },
                {
                    "name": "expected_answer_exact",
                    "label": f"Answer before stop ID equals {expected_answer!r}",
                    "scope": "independent_reference",
                    "actual": int(exact_answer),
                    "operator": "==",
                    "expected": 1,
                    "passed": exact_answer,
                },
            ],
        },
    )
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert native_answer == expected_answer.casefold()
    assert reference_answer == expected_answer.casefold()
