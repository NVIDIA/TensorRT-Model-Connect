# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pinned Moonshine native speech transcription and token parity."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "moonshine_streaming"
TASKS = frozenset({"speech_transcription"})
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
            "scope": "shared_component_reference",
            "shared_components": "Transformers MoonshineStreamingRotaryEmbedding generates RoPE tables for both paths; this comparison validates native execution using those shared tables",
            "enforced": True,
            "native": paths[0],
            "reference": paths[1],
            "checks": [dict(check, scope="contract") for check in checks],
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


def _word_error_rate(hypothesis: str, reference: str) -> float:
    """Word-level edit distance over the reference length, on lower-case words without punctuation."""
    import re

    def words(text):
        return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()

    hyp, ref = words(hypothesis), words(reference)
    previous = list(range(len(hyp) + 1))
    for index, word in enumerate(ref, 1):
        current = [index]
        for column, other in enumerate(hyp, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (word != other),
                )
            )
        previous = current
    return previous[-1] / max(len(ref), 1)


def test_word_error_rate_counts_word_edits():
    assert _word_error_rate("the cat sat", "the cat sat") == 0.0
    assert _word_error_rate("The cat, sat.", "the cat sat") == 0.0
    assert _word_error_rate("the dog sat", "the cat sat") == 1 / 3
    assert _word_error_rate("the cat", "the cat sat") == 1 / 3
    assert _word_error_rate("", "the cat sat") == 1.0


def test_official_checkpoint_e2e(case_name, tmp_path, monkeypatch, request):
    _, manifest, case = CASES[case_name]
    record_evidence("inputs", {"manifest": manifest, "case": case})
    record_evidence(
        "thresholds",
        {
            key: value
            for key, value in case.items()
            if any(
                word in key
                for word in ("error", "cosine", "atol", "rtol", "snr", "rmse", "max_abs")
            )
        },
    )
    for asset_key in ("image", "test_image", "audio"):
        if asset_key in case:
            for asset_path in (TEST_ROOT / case[asset_key], TEST_ROOT / "data" / case[asset_key]):
                if asset_path.is_file():
                    record_evidence("inputs", {asset_key: asset_path})
                    break
    import wave
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    _, manifest, case = CASES[case_name]
    with evidence_stage("checkpoint"):
        directory = _model_dir(manifest)
        record_evidence("checkpoint", _checkpoint_identity(manifest, directory))
    binary, runtime_root = _runtime()
    with evidence_stage("reference"):
        processor = AutoProcessor.from_pretrained(directory)
    fixture = TEST_ROOT / "data" / case["audio"]
    with wave.open(str(fixture), "rb") as stream:
        with evidence_stage("comparison"):
            assert stream.getframerate() == 16000
        with evidence_stage("comparison"):
            assert stream.getnchannels() == 1 and stream.getsampwidth() == 2
        raw = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    bundle = tmp_path / manifest["bundle"]
    with evidence_stage("build"):
        _build(directory, bundle, manifest)
    record_evidence("bundle", {"path": str(bundle), "manifest": manifest})
    precision = torch.get_float32_matmul_precision()
    request.addfinalizer(lambda: torch.set_float32_matmul_precision(precision))
    torch.set_float32_matmul_precision("highest")
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    with evidence_stage("reference"):
        reference = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                directory, dtype=torch.float32, attn_implementation="eager"
            )
            .eval()
            .to("cuda")
        )
    for gain in (1, 0.25):
        pcm = (raw.astype(np.float32) * gain).astype("<i2")
        audio = pcm.astype(np.float32) / 32768
        path = tmp_path / f"speech-{gain}.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(16000)
            stream.writeframes(pcm.tobytes())
        inputs = processor(
            audio=audio,
            sampling_rate=16000,
            padding="max_length",
            max_length=manifest["max_samples"],
            pad_to_multiple_of=80,
            return_tensors="pt",
            return_attention_mask=True,
        ).to("cuda")
        with evidence_stage("comparison"):
            assert inputs.input_values.shape == (1, manifest["max_samples"])
        with evidence_stage("reference"), torch.no_grad():
            generated = reference.generate(
                **inputs, do_sample=False, max_new_tokens=case["max_new_tokens"]
            )
        with evidence_stage("comparison"):
            assert generated[0, 0].item() == reference.config.decoder_start_token_id
        expected_ids = generated[0, 1:].tolist()
        expected_text = processor.batch_decode([expected_ids], skip_special_tokens=True)[0]
        payload = _run_json(
            binary,
            runtime_root,
            bundle,
            case,
            "transcribe",
            "--input",
            str(path),
            "--max-output-tokens",
            str(case["max_new_tokens"]),
            "--source-language",
            "en",
        )
        record_evidence("inputs", {"gain": gain, "audio": path, "sample_rate": 16000})
        bound = case.get("max_word_error_rate")
        if bound is None:
            record_evidence("thresholds", {"text": "exact equality", "token_ids": "exact equality"})
        else:
            record_evidence("thresholds", {"max_word_error_rate": bound})
        record_evidence("native", {"gain": gain, **payload})
        record_evidence(
            "reference",
            {
                "mode": "hf_transformers",
                "shared_components": "RoPE tables use Transformers MoonshineStreamingRotaryEmbedding in both implementations; token/text parity validates native execution with shared table generation",
                "gain": gain,
                "text": expected_text,
                "token_ids": expected_ids,
            },
        )
        word_error_rate = _word_error_rate(payload["text"], expected_text)
        if bound is None:
            with evidence_stage("comparison"):
                assert payload["token_ids"] == expected_ids
            with evidence_stage("comparison"):
                assert payload["text"] == expected_text
        else:
            # fp16 and FP8 builds round differently from the float32 reference, so a near tie can
            # pick another token; the transcript must stay within the case's word error rate.
            with evidence_stage("comparison"):
                assert (
                    payload["token_ids"]
                    and payload["token_ids"][-1] == reference.config.eos_token_id
                )
            with evidence_stage("comparison"):
                assert word_error_rate <= bound, (word_error_rate, payload["text"], expected_text)
        with evidence_stage("comparison"):
            assert len(expected_text.split()) >= 30
        with evidence_stage("comparison"):
            assert expected_ids[-1] == reference.config.eos_token_id
        if bound is None:
            checks = [
                {
                    "name": "token_mismatch",
                    "actual": int(payload["token_ids"] != expected_ids),
                    "operator": "==",
                    "expected": 0,
                    "passed": payload["token_ids"] == expected_ids,
                },
                {
                    "name": "text_mismatch",
                    "actual": int(payload["text"] != expected_text),
                    "operator": "==",
                    "expected": 0,
                    "passed": payload["text"] == expected_text,
                },
            ]
        else:
            checks = [
                {
                    "name": "word_error_rate",
                    "actual": word_error_rate,
                    "operator": "<=",
                    "expected": bound,
                    "passed": word_error_rate <= bound,
                }
            ]
        _record_comparison(
            tmp_path,
            f"transcript-{gain}",
            payload,
            {"text": expected_text, "token_ids": expected_ids},
            checks,
        )
        print(
            f"Moonshine gain={gain}, tokens={len(expected_ids)}, word error rate vs reference "
            f"{word_error_rate:.4f}, exact={payload['token_ids'] == expected_ids}, text={expected_text!r}"
        )
