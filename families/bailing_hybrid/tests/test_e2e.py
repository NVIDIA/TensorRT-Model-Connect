# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Ling3 MoE parity through native incremental text continuation.

Oracles: a case without ``logit_margin`` (FP32 bundle) must generate exactly the FP32
Transformers model's greedy tokens and text. A case with ``logit_margin`` (FP8 bundles, whose
rounding can flip a near tie) passes when every generated token is within that margin of the
FP32 model's largest logit given the prompt and the bundle's own earlier tokens, and when the
bundle's engines, teacher-forced on ``teacher_forced_texts``, stay within
``teacher_forced_kl_max`` mean KL divergence of the FP32 model.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
from functools import cache
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

from ._checkpoint import checkpoint_record

FAMILY = "bailing_hybrid"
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
    return path


def _reference_python() -> Path:
    variable = "TRTMC_BAILING_HYBRID_REFERENCE_PYTHON"
    if variable in os.environ:
        python = _required_path(os.environ[variable], variable).absolute()
        assert python.is_file() and os.access(python, os.X_OK), (
            f"{variable} is not an executable file"
        )
        return python
    from tools.ci.environment import prepared_python

    # Preserve the venv path; resolving its symlink selects the base Python.
    return prepared_python(TEST_ROOT.parents[2], FAMILY, dict(os.environ))


@cache
def _native_test_binary(name: str) -> Path:
    """Build source-only helpers in the configured native test tree."""
    build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2", "--target", name],
        check=True,
        timeout=600,
    )
    return _required_path(str(build_dir / name), name)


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


def test_official_checkpoint_e2e(case_name, tmp_path):
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "thresholds",
        {
            key: value
            for key, value in case.items()
            if any(
                word in key
                for word in ("error", "cosine", "atol", "rtol", "snr", "rmse", "max_abs", "margin")
            )
        },
    )
    for asset_key in ("image", "test_image", "audio"):
        if asset_key in case:
            for asset_path in (TEST_ROOT / case[asset_key], TEST_ROOT / "data" / case[asset_key]):
                if asset_path.is_file():
                    record_evidence("inputs", {asset_key: asset_path})
                    break
    import gc
    import torch

    _, manifest, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
        record_evidence(
            "checkpoint",
            checkpoint_record(
                directory,
                manifest,
                local_override=bool(os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")),
            ),
        )
    _, runtime_root = _runtime()
    runner = _native_test_binary("test_bailing_hybrid_runtime")
    with evidence_stage("comparison"):
        assert runner.is_file()
    reference_input = tmp_path / "reference-input.json"
    reference_output = tmp_path / "reference-output.json"

    def reference(payload):
        reference_input.write_text(json.dumps(payload))
        with evidence_stage("reference"):
            python = _reference_python()
            record_evidence(
                "reference_environment", {"python": str(python), "transformers_version": "4.57.6"}
            )
            completed = subprocess.run(
                [
                    str(python),
                    str(TEST_ROOT / "reference.py"),
                    str(directory),
                    str(reference_input),
                    str(reference_output),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=int(case.get("runtime_timeout_s", 3600)),
            )
            assert completed.returncode == 0, completed.stderr + completed.stdout
            return json.loads(reference_output.read_text())

    margin = case.get("logit_margin")
    expected = None if margin is not None else reference(case)
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    gc.collect()
    torch.cuda.empty_cache()
    requests = [
        {"prompt": prompt, "max_new_tokens": case["max_new_tokens"]} for prompt in case["prompts"]
    ]
    with evidence_stage("runtime"):
        completed = subprocess.run(
            [str(runner), str(bundle), str(runtime_root)],
            input=json.dumps(requests),
            text=True,
            capture_output=True,
            check=False,
            timeout=case.get("runtime_timeout_s", 3600),
        )
    record_evidence(
        "runtime_process",
        {
            "argv": completed.args,
            "returncode": completed.returncode,
            "stdout": (completed.stdout or "")[-4096:],
            "stderr": (completed.stderr or "")[-16384:],
        },
    )
    with evidence_stage("comparison"):
        assert completed.returncode == 0, completed.stderr + completed.stdout
    payload = json.loads(completed.stdout.splitlines()[-1])
    record_evidence("inputs", {"requests": requests})
    record_evidence("native", {"generations": payload})
    if margin is not None:
        eos = json.loads((directory / "config.json").read_text())["eos_token_id"]
        gaps = reference(dict(case, native=payload, forced_tokens=manifest["max_sequence_length"]))
        forced = torch.load(str(reference_output) + ".pt")
        with evidence_stage("comparison"):
            kl = _engine_kl(bundle, forced) if forced else None
        _near_greedy(tmp_path, case, payload, gaps, margin, eos, kl)
        return
    record_evidence("thresholds", {"tokens_and_text": "exact equality for every prompt"})
    record_evidence("reference", {"mode": "hf_transformers", "generations": expected})
    with evidence_stage("comparison"):
        assert payload == expected
    with evidence_stage("comparison"):
        assert all(item["text"].strip() for item in payload)
    _record_comparison(
        tmp_path,
        "greedy-generations",
        payload,
        expected,
        [
            {
                "name": "generation_mismatch",
                "actual": int(payload != expected),
                "operator": "==",
                "expected": 0,
                "passed": payload == expected,
            },
        ],
    )
    print(f"Ling3 exact native greedy generations: {payload!r}", flush=True)


def _read_section(bundle: Path, name: str) -> bytes:
    with bundle.open("rb") as built:
        assert built.read(8) == b"BUNDLE\x01\x00"
        header_size = struct.unpack("<Q", built.read(8))[0]
        header = json.loads(built.read(header_size))
        section = header["sections"][name]
        built.seek(16 + header_size + section["offset"])
        return built.read(section["length"])


def _engine_kl(bundle: Path, forced: list[dict]) -> float:
    """Mean KL(Transformers FP32 || bundle) over teacher-forced token sequences.

    The bundle's engines run like the native runtime: one token per step through the
    embedding, every layer (KDA state and convolution taps, or the MLA cache, carried from
    step to step) and the head.
    """
    import tensorrt as trt
    import torch

    config = json.loads(_read_section(bundle, "runtime.json"))
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    names = ["embedding.plan", *(f"layer.{i}.plan" for i in range(config["layers"])), "head.plan"]
    engines = [runtime.deserialize_cuda_engine(_read_section(bundle, name)) for name in names]
    contexts = [engine.create_execution_context() for engine in engines]
    stream = torch.cuda.current_stream()
    carried = {
        "mla": (("present_k", "cache_k"), ("present_v", "cache_v")),
        "kda": (("present_state", "state"),)
        + tuple((f"present_conv_{c}", f"conv_{c}") for c in "qkv"),
    }

    def buffers(engine):
        result = {}
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            dtype = torch.int32 if engine.get_tensor_dtype(name) == trt.int32 else torch.float32
            shape = tuple(engine.get_tensor_shape(name))
            result[name] = torch.zeros(shape, dtype=dtype, device="cuda")
        return result

    def run(index, tensors):
        for name, tensor in tensors.items():
            contexts[index].set_tensor_address(name, tensor.data_ptr())
        assert contexts[index].execute_async_v3(stream.cuda_stream)

    total, count = 0.0, 0
    for sequence in forced:
        io = [buffers(engine) for engine in engines]
        log_probs = []
        for position, token in enumerate(sequence["ids"][:-1]):
            io[0]["input_ids"].fill_(token)
            run(0, io[0])
            hidden = io[0]["result"]
            for layer, kind in enumerate(config["layer_types"], start=1):
                tensors = io[layer]
                tensors["hidden"].copy_(hidden)
                if "position" in tensors:
                    tensors["position"].fill_(position)
                run(layer, tensors)
                for present, state in carried[kind]:
                    tensors[state].copy_(tensors[present])
                hidden = tensors["result"]
            io[-1]["hidden"].copy_(hidden)
            run(len(engines) - 1, io[-1])
            log_probs.append(torch.log_softmax(io[-1]["logits"].reshape(-1), -1))
        actual = torch.stack(log_probs)
        assert torch.isfinite(actual).all()
        expected = sequence["log_probs"].cuda()
        total += float((expected.exp() * (expected - actual)).sum())
        count += actual.shape[0]
    return total / count


def _near_greedy(tmp_path, case, payload, reference, margin, eos, kl):
    """Every generated token within ``margin`` of the FP32 model's greedy logit, and the
    teacher-forced KL within ``teacher_forced_kl_max``."""
    gaps = [gap for item in reference for gap in item["logit_gaps"]]
    stops = all(
        len(item["token_ids"]) == case["max_new_tokens"] or item["token_ids"][-1] == eos
        for item in payload
    )
    texts = all(
        item["text"] == expected["text"] and item["text"].strip()
        for item, expected in zip(payload, reference, strict=True)
    )
    bound = case.get("teacher_forced_kl_max")
    assert bound is None or case.get("teacher_forced_texts"), "KL bound needs teacher_forced_texts"
    print(
        f"Ling3 largest greedy logit gap {max(gaps):.4g} (bound {margin}), teacher-forced KL "
        f"{kl} (bound {bound}): {payload!r}",
        flush=True,
    )
    record_evidence("reference", {"mode": "hf_transformers_logit_gaps", "gaps": reference})
    _record_comparison(
        tmp_path,
        "greedy-logit-gaps",
        payload,
        reference,
        [
            {
                "name": "greedy_logit_gap",
                "actual": max(gaps),
                "operator": "<=",
                "expected": margin,
                "passed": max(gaps) <= margin,
            },
            *(
                []
                if bound is None
                else [
                    {
                        "name": "teacher_forced_kl",
                        "actual": kl,
                        "operator": "<=",
                        "expected": bound,
                        "passed": kl <= bound,
                    }
                ]
            ),
            {
                "name": "stops_at_cap_or_eos",
                "actual": int(stops),
                "operator": "==",
                "expected": 1,
                "passed": stops,
            },
            {
                "name": "text_is_the_token_decoding",
                "actual": int(texts),
                "operator": "==",
                "expected": 1,
                "passed": texts,
            },
        ],
    )
    with evidence_stage("comparison"):
        assert max(gaps) <= margin, f"greedy logit gap {max(gaps):.4g} > {margin}"
        if bound is not None:
            assert kl is not None and kl <= bound, f"teacher-forced KL {kl} > {bound}"
        assert stops
        assert texts


def test_native_tokenizer(case_name):
    from transformers import AutoTokenizer

    _, manifest, _ = CASES[case_name]
    directory = _model_dir(manifest)
    runner = _native_test_binary("test_bailing_hybrid_tokenizer")
    reference = AutoTokenizer.from_pretrained(directory)
    for text in [
        "The capital of Germany is",
        "1234567890 42",
        "def f(x):\n    return x + 1\n",
        "Grüße 世界 Αλφα 😀",
        "café cafe\u0301 Å A\u030a",
        "We're ready.\t\n",
        "<|im_start|>user\nHello<|im_end|>",
    ]:
        completed = subprocess.run(
            [str(runner), str(directory / "tokenizer.json"), text],
            text=True,
            capture_output=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr + completed.stdout
        assert json.loads(completed.stdout) == reference.encode(text)
