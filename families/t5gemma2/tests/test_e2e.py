# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned T5Gemma 2 parity through native incremental text continuation.

Oracles: a case without ``logit_margin`` (FP32 bundle) must generate exactly the FP32
Transformers model's greedy tokens and text. A case with ``logit_margin`` (bf16 bundle, whose
rounding can flip a near tie) passes when every generated token is within that margin of the
FP32 model's largest logit given the same source and the bundle's own earlier tokens.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "t5gemma2"
TASKS = frozenset({"text_continuation"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _selected_cases(config) -> tuple[list[str], bool]:
    model_filters = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            (
                line.strip()
                for line in Path(models_file).read_text(encoding="utf-8").splitlines()
                if line.strip() and (not line.lstrip().startswith("#"))
            )
        )
    testcase_filters = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update((item.strip() for item in str(raw).split(",") if item.strip()))
    if not model_filters and (not testcase_filters):
        return (sorted(CASES), False)
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or (manifest["name"] in model_filters)
        )
        testcase_match = not testcase_filters or name in testcase_filters
        if model_match and testcase_match:
            selected.append(name)
    return (sorted(selected), True)


def pytest_generate_tests(metafunc) -> None:
    if "case_name" in metafunc.fixturenames:
        names, enabled = _selected_cases(metafunc.config)
        parameters = names
        if not enabled:
            parameters = [
                pytest.param(
                    name,
                    marks=pytest.mark.skip(
                        reason="direct E2E requires one of the three explicit E2E selectors"
                    ),
                )
                for name in names
            ]
        metafunc.parametrize("case_name", parameters, ids=names)


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path.resolve()


def _record_comparison(tmp_path, label, native, reference, checks):
    """Retain the output pair and the result of already enforced comparisons."""
    if not evidence_enabled():
        return
    import numpy as np

    paths = []
    for role, value in (("native", native), ("reference", reference)):
        if isinstance(value, np.ndarray):
            path = tmp_path / f"{label}-{role}.npz"
            np.savez_compressed(path, output=value)
        else:
            path = tmp_path / f"{label}-{role}.json"
            path.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
        paths.append(path)
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": [dict(check, scope="independent_reference") for check in checks],
        },
    )


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return _required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"], revision=manifest.get("hf_revision"), local_files_only=True
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {manifest['hf_id']}"
        ) from error
    return Path(snapshot)


def _checkpoint_identity(manifest: dict, directory: Path) -> dict:
    # An arbitrary override can establish parity, but cannot establish a Hub revision.
    override = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    return {
        "repo_id": manifest["hf_id"],
        "revision": None if override else manifest["hf_revision"],
        "directory": str(directory.resolve()),
        "provenance": "unverified_local_override" if override else "pinned_hub_snapshot",
        "precision": manifest["precision"],
    }


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    assert torch.cuda.device_count() >= 1, f"selected {FAMILY} E2E requires one GPU"
    return (binary, runtime_root)


def _build(model_dir: Path, bundle: Path, manifest: dict) -> None:
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=bundle,
            family=FAMILY,
            task=manifest["task"],
            precision=manifest["precision"],
            max_sequence_length=manifest.get("max_sequence_length"),
            image_height=manifest.get("image_height"),
            image_width=manifest.get("image_width"),
            video_num_frames=manifest.get("video_num_frames"),
            max_batch_size=int(manifest.get("max_batch_size", 1)),
            tensor_parallel_size=int(manifest["tensor_parallel_size"]),
            quantization=manifest.get("quantization"),
            fp32_layers=tuple((int(layer) for layer in manifest.get("fp32_layers", ()))),
        )
    )


def _run_json(
    binary: Path,
    runtime_root: Path,
    bundle: Path,
    case: dict,
    command: str,
    *arguments: str,
) -> dict:
    with evidence_stage("runtime"):
        invocation = [
            str(binary),
            command,
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            *arguments,
        ]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ":".join(
            (value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value)
        )
        completed = subprocess.run(
            invocation,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=int(case.get("runtime_timeout_s", 3600)),
        )
        record_evidence(
            "native_process",
            {
                "argv": completed.args,
                "stdout": (completed.stdout or "")[-4096:],
                "stderr": (completed.stderr or "")[-16384:],
                "returncode": completed.returncode,
            },
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout
        payloads = []
        for line in completed.stdout.split("\n"):
            start = line.find("{")
            if start >= 0:
                try:
                    payloads.append(json.loads(line[start:]))
                except json.JSONDecodeError:
                    pass
        assert payloads, f"native {command} returned no JSON: {completed.stdout[-1000:]}"
        assert all((payload == payloads[0] for payload in payloads))
        return payloads[0]


def _greedy_gaps(model, inputs, start, generated):
    """Per generated token: the largest FP32 logit minus that token's logit, same prefix."""
    import torch

    # The last generated token is never fed back.
    decoder = torch.tensor([[start, *generated[:-1]]], dtype=torch.long, device=model.device)
    with torch.no_grad():
        logits = model(**inputs, decoder_input_ids=decoder, use_cache=False).logits[0].float()
    chosen = logits.gather(1, torch.tensor(generated, device=model.device)[:, None])[:, 0]
    return (logits.max(dim=1).values - chosen).tolist()


def _check_near_greedy(tmp_path, index, payload, gaps, margin, *, count, eos, decoded):
    checks = {
        "greedy_logit_gap": (max(gaps), "<=", margin),
        "stops_at_cap_or_eos": (
            int(len(payload["token_ids"]) == count or payload["token_ids"][-1] == eos),
            "==",
            1,
        ),
        "text_is_the_token_decoding": (int(payload["text"] == decoded), "==", 1),
    }
    _record_comparison(
        tmp_path,
        f"generation-{index}",
        {key: payload[key] for key in ("token_ids", "text")},
        {"logit_gaps": gaps},
        [
            dict(
                name=name,
                actual=actual,
                operator=operator,
                expected=expected,
                passed=actual <= expected if operator == "<=" else actual == expected,
            )
            for name, (actual, operator, expected) in checks.items()
        ],
    )
    with evidence_stage("comparison"):
        print(f"largest greedy logit gap {max(gaps):.4g} (margin {margin})")
        assert max(gaps) <= margin, f"greedy logit gap {max(gaps):.4g} > {margin}"
        assert len(payload["token_ids"]) == count or payload["token_ids"][-1] == eos
        assert payload["text"] == decoded
        assert decoded.strip()


def test_official_checkpoint_e2e(case_name, tmp_path, monkeypatch, request):
    import torch
    from transformers import AutoTokenizer, T5Gemma2ForConditionalGeneration

    _, manifest, case = CASES[case_name]
    margin = case.get("logit_margin")
    record_evidence("inputs", {"manifest": manifest, "case": case})
    if margin is None:
        record_evidence("thresholds", {"token_ids": "exact equality", "text": "exact equality"})
    else:
        record_evidence("thresholds", {"greedy_logit_gap": f"<= {margin}"})
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
        record_evidence("checkpoint", _checkpoint_identity(manifest, directory))
    binary, runtime_root = _runtime()
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    precision = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(precision))
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    with evidence_stage("reference"):
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        reference = (
            T5Gemma2ForConditionalGeneration.from_pretrained(
                directory,
                dtype=torch.float32,
                attn_implementation="eager",
                local_files_only=True,
            )
            .eval()
            .float()
            .to("cuda")
        )
    for index, prompt in enumerate(case["prompts"]):
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
        if margin is not None:
            payload = _run_json(
                binary,
                runtime_root,
                bundle,
                case,
                "run",
                "--task",
                manifest["task"],
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(case["max_new_tokens"]),
            )
            record_evidence("native", payload)
            with evidence_stage("reference"):
                gaps = _greedy_gaps(
                    reference, inputs, manifest["decoder_start_token_id"], payload["token_ids"]
                )
            record_evidence("reference", {"logit_gaps": gaps, "mode": "hf_transformers"})
            _check_near_greedy(
                tmp_path,
                index,
                payload,
                gaps,
                margin,
                count=case["max_new_tokens"],
                eos=reference.config.eos_token_id,
                decoded=tokenizer.decode(payload["token_ids"], skip_special_tokens=True),
            )
            continue
        with evidence_stage("reference"), torch.no_grad():
            generated = reference.generate(
                **inputs,
                do_sample=False,
                use_cache=False,
                decoder_start_token_id=manifest["decoder_start_token_id"],
                max_new_tokens=case["max_new_tokens"],
            )
        expected_ids = generated[0, 1:].tolist()
        expected_text = tokenizer.decode(expected_ids, skip_special_tokens=True)
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "run",
            "--task",
            manifest["task"],
            "--prompt",
            prompt,
            "--max-new-tokens",
            str(case["max_new_tokens"]),
        )
        record_evidence(
            "inputs", {"prompt": prompt, "encoder_input_ids": inputs["input_ids"][0].tolist()}
        )
        record_evidence("native", payload)
        expected = {"token_ids": expected_ids, "text": expected_text}
        record_evidence("reference", dict(expected, mode="hf_transformers"))
        checks = [
            dict(
                name=key + "_mismatch",
                actual=int(payload[key] != expected[key]),
                operator="==",
                expected=0,
                passed=payload[key] == expected[key],
            )
            for key in ["token_ids", "text"]
        ]
        _record_comparison(tmp_path, f"generation-{index}", payload, expected, checks)
        with evidence_stage("comparison"):
            assert payload["token_ids"] == expected_ids
            assert payload["text"] == expected_text
            assert expected_text.strip()
