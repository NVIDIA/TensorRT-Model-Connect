# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned FlexOlmo checkpoint through the native Task and an independent reference.

An fp32 case must reproduce the FP32 ``transformers`` greedy tokens exactly. A bf16 case is
teacher-forced instead: the bundle's block engines are fed the FP32 ``transformers`` greedy tokens
one step at a time, like the native runtime, for ``prompts`` and ``teacher_forced_prompts``. At
every step the engine is scored against the FP32 logits of the same prefix (case fields):

* ``teacher_forced_top1_min``: the share of steps where the engine picks the FP32 token;
* ``teacher_forced_kl_mean``: the mean KL(FP32 || engine).

The native runtime runs ``prompts`` greedily and must pick the engine's token at every step while
its text still follows the FP32 tokens. A free-running bf16 continuation may leave the FP32 text
after one near tie, so its later tokens are not compared.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tensorrt_model_connect import BuildRequest, build
from tensorrt_model_connect.model_support import load_model_metadata, resolve_family
from tools.e2e_evidence import evidence_stage, record_evidence

from families.flex_olmo.tests import reference as reference_runner
from families.flex_olmo.tests.engine_steps import read_bundle, teacher_forced_logits
from families.flex_olmo.tests.tokenizer_check import check_tokenizer

ROOT = Path(__file__).parent
MANIFESTS = [
    json.loads(path.read_text(encoding="utf-8")) for path in sorted((ROOT / "manifests").glob("*.json"))
]
CASES = {case["name"]: (manifest, case) for manifest in MANIFESTS for case in manifest["testcases"]}


def _select_case(case_name, manifest, request):
    config = request.config

    def option_names(option):
        return {name.strip() for value in config.getoption(option) for name in value.split(",") if name.strip()}

    models = option_names("--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = option_names("--e2e-testcase")
    if not models and not cases:
        pytest.skip("select FlexOlmo E2E")
    if models and not models.intersection({manifest["family"], manifest["name"], case_name}):
        pytest.skip(f"{case_name} was not selected")
    if cases and case_name not in cases:
        collected = {
            str(item.callspec.params["case_name"])
            for item in request.session.items
            if (getattr(item, "originalname", "") or "").endswith("e2e")
            and "case_name" in getattr(getattr(item, "callspec", None), "params", {})
        }
        if models or not cases.intersection(collected):
            pytest.fail(f"no FlexOlmo testcase matches the requested filters: {sorted(cases)}")
        pytest.skip(f"{case_name} was not selected")


def _checkpoint(manifest):
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(
        repo_id=manifest["hf_id"], revision=manifest["hf_revision"], local_files_only=True,
    ))


def _run(command, timeout):
    argv = [str(part) for part in command]
    record_evidence("commands", {"argv": argv})
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=timeout)


def _record_comparison(label, native_path, reference_path, comparisons):
    record_evidence("reference_comparison", {
        "label": label, "scope": "independent_reference", "enforced": True,
        "native": native_path, "reference": reference_path,
        "checks": [
            {"name": name, "label": title, "scope": "independent_reference",
             "actual": int(equal), "operator": "==", "expected": 1, "passed": equal}
            for name, title, equal in comparisons
        ],
    })


def _requests(path, prompts, max_new_tokens):
    path.write_text(json.dumps([
        {"prompt": prompt, "max_new_tokens": max_new_tokens} for prompt in prompts
    ], ensure_ascii=False, indent=2), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("case_name", list(CASES))
def test_flex_olmo_e2e(case_name, request, tmp_path):
    manifest, case = CASES[case_name]
    _select_case(case_name, manifest, request)
    model_dir = _checkpoint(manifest)
    assert resolve_family(load_model_metadata(model_dir))[0] == manifest["family"]
    assert case["reference_precision"] == "fp32"
    runtime = Path(os.environ["TRTMC_RUNTIME_ROOT"])
    native_build = Path(os.environ.get("TRTMC_NATIVE_BUILD_DIR", runtime))
    binary = Path(os.environ["TRTMC_BINARY"])
    exact = manifest["precision"] == "fp32" and manifest.get("quantization", "none") == "none"

    requests = tmp_path / "flex-olmo-requests.json"
    payload = _requests(requests, case["prompts"], case["max_new_tokens"])
    record_evidence("inputs", {
        "prompt": "\n\n".join(item["prompt"] for item in payload),
        "request_file": requests,
        "requests": payload,
    })
    record_evidence("checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]})

    with evidence_stage("native_helpers"):
        _run(["cmake", "--build", native_build, "--target", "flex_olmo_e2e", "flex_olmo_tokenizer"], 1800)
        check_tokenizer(model_dir / "tokenizer.json", native_build / "flex_olmo_tokenizer", tmp_path / "tokenizer-requests.json")

    # The reference runs first, in its own process, so its FP32 model leaves the GPU before the engines load.
    reference_path = tmp_path / "reference.json"
    reference_requests = requests
    logits_path = tmp_path / "reference-logits.pt"
    if not exact:
        reference_requests = tmp_path / "flex-olmo-reference-requests.json"
        _requests(reference_requests, [*case["prompts"], *case.get("teacher_forced_prompts", ())], case["max_new_tokens"])
    with evidence_stage("reference"):
        _run([sys.executable, reference_runner.__file__, model_dir, reference_requests, reference_path,
              *(() if exact else (logits_path,))], 2700)
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    record_evidence("reference", {
        "text": "\n\n".join(item["text"] for item in reference),
        "responses": reference,
        "file": reference_path,
    })

    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        build(BuildRequest(
            model_dir, bundle, manifest["family"], manifest["task"], manifest["precision"],
            max_sequence_length=manifest["max_sequence_length"],
            tensor_parallel_size=manifest["tensor_parallel_size"],
            quantization=manifest.get("quantization", "none"),
        ))

    with evidence_stage("native"):
        result = _run([
            native_build / "flex_olmo_e2e", bundle, runtime, requests, model_dir / "tokenizer.json",
            manifest["max_sequence_length"],
        ], 2700)
    actual = json.loads(result.stdout.strip().splitlines()[-1])
    actual_path = tmp_path / "native.json"
    actual_path.write_text(json.dumps(actual, ensure_ascii=False, indent=2), encoding="utf-8")
    record_evidence("native", {
        "text": "\n\n".join(item["text"] for item in actual),
        "responses": actual,
        "file": actual_path,
    })
    assert len(actual) == len(payload)
    assert len({tuple(item["token_ids"]) for item in reference}) == len(reference)
    with evidence_stage("compare"):
        if exact:
            assert len(reference) == len(payload)
            _compare_exact(payload, actual, reference, actual_path, reference_path)
        else:
            _compare_teacher_forced(manifest, case, actual, reference, bundle, logits_path)

    first = payload[0]
    with evidence_stage("cli"):
        result = _run([
            binary, "run", bundle, "--runtime-root", runtime,
            "--prompt", first["prompt"], "--max-new-tokens", first["max_new_tokens"],
        ], 2700)
        cli = json.loads(result.stdout.strip().splitlines()[-1])
        cli_path = tmp_path / "cli-native.json"
        cli_path.write_text(json.dumps(cli, ensure_ascii=False), encoding="utf-8")
        expected = reference[0] if exact else actual[0]
        expected_path = reference_path if exact else actual_path
        cli_ids, expected_ids = cli["token_ids"], expected["token_ids"]
        cli_text, expected_text = cli["text"], expected["text"]
        _record_comparison("CLI output for " + first["prompt"], cli_path, expected_path, [
            ("token_ids", "Exact CLI token IDs", cli_ids == expected_ids),
            ("text", "Exact CLI decoded continuation", cli_text == expected_text),
        ])
        assert cli_ids == expected_ids
        assert cli_text == expected_text


def _compare_exact(payload, actual, reference, actual_path, reference_path):
    for item, native, expected in zip(payload, actual, reference, strict=True):
        native_ids, reference_ids = native["token_ids"], expected["token_ids"]
        native_text, reference_text = native["text"], expected["text"]
        assert 0 < len(reference_ids) <= item["max_new_tokens"] and reference_text.strip()
        native_prefix, reference_prefix = native["source_ids"], expected["source_ids"]
        _record_comparison(item["prompt"], actual_path, reference_path, [
            ("source_ids", "Exact model input token IDs", native_prefix == reference_prefix),
            ("token_ids", "Exact generated token IDs", native_ids == reference_ids),
            ("text", "Exact decoded continuation", native_text == reference_text),
        ])
        assert native_prefix == reference_prefix
        assert native_ids == reference_ids
        assert native_text == reference_text


def _compare_teacher_forced(manifest, case, actual, reference, bundle, logits_path):
    """Feed the FP32 greedy tokens through the bundle's engines and score every step."""
    import torch

    thresholds = {key: float(case[key]) for key in ("teacher_forced_top1_min", "teacher_forced_kl_mean")}
    record_evidence("thresholds", thresholds)
    label = manifest.get("quantization", "none")
    label = manifest["precision"] if label == "none" else label
    expected_rows = torch.load(logits_path)
    plans, embedding = read_bundle(bundle)
    rows = teacher_forced_logits(
        plans, embedding, [item["source_ids"] + item["token_ids"][:-1] for item in reference]
    )
    agree, kl = [], []
    for index, (item, expected, engine) in enumerate(zip(reference, expected_rows, rows, strict=True)):
        engine = engine[len(item["source_ids"]) - 1 :]
        assert engine.shape == expected.shape and torch.isfinite(engine).all()
        picks = engine.argmax(-1)
        target = torch.log_softmax(expected.double(), -1)
        step_kl = (target.exp() * (target - torch.log_softmax(engine.double(), -1))).sum(-1)
        step_agree = picks == expected.argmax(-1)
        note = ""
        if index < len(actual):
            native = actual[index]
            assert native["source_ids"] == item["source_ids"]
            # While the runtime follows the FP32 prefix it must pick what the forced engine picks.
            native_ids, tokens = native["token_ids"], item["token_ids"]
            shared = next(
                (step for step, (a, b) in enumerate(zip(native_ids, tokens)) if a != b),
                min(len(native_ids), len(tokens)),
            )
            compared = min(shared + 1, len(native_ids), len(picks))
            assert native_ids[:compared] == picks[:compared].tolist(), (item, native_ids)
            note = f"; native runtime follows FP32 for {shared} tokens"
        record_evidence("reference", {
            "mode": "hf_transformers_fp32_teacher_forced",
            "source_ids": item["source_ids"],
            "token_ids": item["token_ids"],
            "engine_picks": picks.tolist(),
            "kl": step_kl.tolist(),
        })
        print(
            f"FlexOlmo {label} case {index}: {len(picks)} steps, top-1 {int(step_agree.sum())}/{len(picks)}, "
            f"KL mean {float(step_kl.mean()):.4f} max {float(step_kl.max()):.4f}{note}"
        )
        agree.append(step_agree)
        kl.append(step_kl)
    top1 = float(torch.cat(agree).double().mean())
    kl_mean = float(torch.cat(kl).mean())
    print(f"FlexOlmo {label} teacher-forced over {sum(map(len, kl))} steps: top-1 {top1:.4f}, KL mean {kl_mean:.5f}")
    checks = [
        ("teacher_forced_top1", top1, ">=", thresholds["teacher_forced_top1_min"], top1 >= thresholds["teacher_forced_top1_min"]),
        ("teacher_forced_kl_mean", kl_mean, "<=", thresholds["teacher_forced_kl_mean"], kl_mean <= thresholds["teacher_forced_kl_mean"]),
    ]
    record_evidence("metrics", {"top1_agreement": top1, "kl_mean": kl_mean})
    record_evidence("reference_comparison", {
        "label": f"{label} teacher-forced against FP32 transformers", "scope": "independent_reference",
        "enforced": True, "native": str(bundle), "reference": str(logits_path),
        "checks": [
            {"name": name, "label": name, "scope": "independent_reference", "actual": value,
             "operator": operator, "expected": bound, "passed": passed}
            for name, value, operator, bound, passed in checks
        ],
    })
    for name, value, operator, bound, passed in checks:
        assert passed, f"{name} {value} is not {operator} {bound}"
