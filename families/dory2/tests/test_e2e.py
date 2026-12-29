# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline BF16 parity on nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16."""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from unittest.mock import Mock

import pytest

from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence


_DIR = Path(__file__).resolve().parent
_MANIFEST = json.loads((_DIR / "manifests" / "dory2-4b.json").read_text(encoding="utf-8"))
_CASES = {case["name"]: case for case in _MANIFEST["testcases"]}


def _checkpoint(manifest: dict) -> Path:
    from huggingface_hub import snapshot_download

    path = Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=os.environ.get("HF_HUB_OFFLINE", "").upper()
            in {"1", "ON", "YES", "TRUE"},
        )
    )
    assert (path / "config.json").is_file(), path
    return path


@pytest.mark.parametrize("offline,local_only", [(None, False), ("0", False), ("on", True)])
def test_checkpoint_pins_revision_and_respects_offline_mode(
    tmp_path: Path, monkeypatch, offline: str | None, local_only: bool
) -> None:
    assert _MANIFEST["hf_revision"]
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    if offline is None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    else:
        monkeypatch.setenv("HF_HUB_OFFLINE", offline)

    assert _checkpoint(_MANIFEST) == tmp_path
    download.assert_called_once_with(
        repo_id=_MANIFEST["hf_id"],
        revision=_MANIFEST["hf_revision"],
        local_files_only=local_only,
    )


def _native_dirs() -> tuple[Path, Path]:
    runtime_raw = os.environ.get("TRTMC_RUNTIME_ROOT")
    assert runtime_raw, "selected Dory2 E2E requires TRTMC_RUNTIME_ROOT"
    runtime_root = Path(runtime_raw)
    assert runtime_root.is_dir(), runtime_root
    assert (runtime_root / "libtrtmc_model_dory2.so").is_file(), runtime_root
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file(), runtime_root

    candidates: list[Path] = []
    if build_raw := os.environ.get("TRTMC_NATIVE_BUILD_DIR"):
        candidates.append(Path(build_raw))
    if binary_raw := os.environ.get("TRTMC_BINARY"):
        candidates.append(Path(binary_raw).parent)
    candidates.append(runtime_root)
    candidates.append(Path(__file__).resolve().parents[3] / "build")
    for candidate in candidates:
        if (candidate / "test_dory2_sdk_cpp").is_file() and (
            candidate / "test_dory2_sdk_c"
        ).is_file():
            return runtime_root, candidate
    raise AssertionError(
        f"test_dory2_sdk_cpp and test_dory2_sdk_c were not found in {candidates}"
    )


@pytest.fixture(scope="module")
def _bundle(tmp_path_factory):
    from tensorrt_model_connect.build import BuildRequest, build

    assert _MANIFEST["tensor_parallel_size"] == 1
    model_dir = _checkpoint(_MANIFEST)
    path = tmp_path_factory.mktemp("dory2") / _MANIFEST["bundle"]
    build(
        BuildRequest(
            model_dir=model_dir,
            output_path=path,
            family=_MANIFEST["family"],
            task=_MANIFEST["task"],
            precision=_MANIFEST["precision"],
            max_sequence_length=_MANIFEST["max_sequence_length"],
        )
    )
    assert path.is_file() and path.stat().st_size
    return path, model_dir


def _run_json(command: list[str], *, env: dict[str, str] | None = None) -> dict:
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600, env=env)
    record_evidence("commands", {"argv": command})
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _reference(model_dir: Path, prompt: Path, maximum: int, num_loops: int) -> dict:
    env = dict(os.environ)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return _run_json(
        [
            sys.executable,
            str(_DIR / "pytorch_reference.py"),
            str(model_dir),
            str(prompt),
            str(maximum),
            "--num-loops",
            str(num_loops),
        ],
        env=env,
    )


def _check_real_tokenizer_parity(build_dir: Path, model_dir: Path, prompt: str) -> None:
    probe = build_dir / "test_dory2_text_runtime"
    if not probe.is_file():
        return
    from tokenizers import Tokenizer as HfTokenizer

    tok_path = model_dir / "tokenizer.json"
    hf = HfTokenizer.from_file(str(tok_path))
    samples = [
        prompt,
        "Hello, world! 2026\n\n  foo   bar",
        "caf\u00e9 \u4f60\u597d\u4e16\u754c \u00d7 3.14159",
        "<think>Let's check $1.10 - $0.05 = $1.05.</think>\nAnswer: $0.05",
    ]
    for sample in samples:
        got = _run_json([str(probe), "probe", str(tok_path), sample])
        expected_ids = hf.encode(sample, add_special_tokens=False).ids
        expected_decoded = hf.decode(expected_ids, skip_special_tokens=True)
        assert got["ids"] == expected_ids, f"tokenizer ID mismatch for {sample!r}"
        assert got["decoded"] == expected_decoded, f"tokenizer decode mismatch for {sample!r}"


def _record_text_diagnostics(native_ids: list[int], reference_ids: list[int]) -> None:
    common = min(len(native_ids), len(reference_ids))
    prefix = next(
        (index for index in range(common) if native_ids[index] != reference_ids[index]), common
    )
    identical = prefix == len(native_ids) == len(reference_ids)
    record_evidence(
        "diagnostics",
        {
            "matching_prefix_tokens": prefix,
            "native_token_count": len(native_ids),
            "reference_token_count": len(reference_ids),
            "first_difference": None
            if identical
            else {
                "index": prefix,
                "native_token_id": native_ids[prefix] if prefix < len(native_ids) else None,
                "reference_token_id": reference_ids[prefix]
                if prefix < len(reference_ids)
                else None,
            },
        },
    )


def _selected(config, case_name: str) -> bool:
    def values(option: str) -> set[str]:
        return {
            name.strip()
            for group in config.getoption(option, default=[]) or []
            for name in group.split(",")
        }

    cases = values("--e2e-testcase")
    models = values("--e2e-model")
    path = config.getoption("--e2e-models-file", default=None)
    if path:
        models |= {
            line.strip()
            for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
    if cases and case_name not in cases:
        return False
    if models:
        return bool({_MANIFEST["family"], _MANIFEST["name"], case_name} & models)
    return bool(cases) or os.environ.get("TRTMC_E2E") == "1"


@pytest.mark.parametrize("case_name", sorted(_CASES))
def test_e2e(case_name: str, request, tmp_path: Path) -> None:
    if not _selected(request.config, case_name):
        pytest.skip("Dory2 real-checkpoint E2E case was not selected")
    runtime_root, build_dir = _native_dirs()
    sdk_cpp = build_dir / "test_dory2_sdk_cpp"
    sdk_c = build_dir / "test_dory2_sdk_c"

    case = _CASES[case_name]
    maximum = case["max_new_tokens"]
    num_loops = case["num_loops"]
    feed = tmp_path / case["prompt_file"]
    feed.write_bytes((_DIR / "data" / case["prompt_file"]).read_bytes().removesuffix(b"\n"))
    prompt = feed.read_bytes().decode("utf-8")
    record_evidence(
        "checkpoint",
        {"id": _MANIFEST["hf_id"], "revision": _MANIFEST["hf_revision"]},
    )
    record_evidence(
        "inputs",
        {"prompt": prompt, "prompt_file": feed, "max_new_tokens": maximum, "num_loops": num_loops},
    )
    with evidence_stage("build"):
        bundle, model_dir = request.getfixturevalue("_bundle")
    with evidence_stage("native"):
        native_cpp = _run_json([
            str(sdk_cpp),
            str(bundle),
            str(runtime_root),
            "text",
            prompt,
            f"max_new_tokens={maximum}",
            f"num_loops={num_loops}",
            "temperature=0",
        ])

        from tokenizers import Tokenizer as HfTokenizer

        prompt_ids = HfTokenizer.from_file(str(model_dir / "tokenizer.json")).encode(
            prompt, add_special_tokens=False
        ).ids
        token_file = tmp_path / "prompt_ids.bin"
        token_file.write_bytes(struct.pack(f"<{len(prompt_ids)}i", *prompt_ids))
        native_c = _run_json([
            str(sdk_c),
            str(bundle),
            str(runtime_root),
            "tokens",
            str(token_file),
            f"max_new_tokens={maximum}",
            f"num_loops={num_loops}",
            "temperature=0",
        ])
        assert native_c["token_ids"] == native_cpp["token_ids"]
        assert native_c["text"] == native_cpp["text"]

        if num_loops == 4 and "TRTMC_BINARY" in os.environ:
            native_cli = _run_json([
                os.environ["TRTMC_BINARY"],
                "run",
                str(bundle),
                "--runtime-root",
                str(runtime_root),
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(maximum),
                "--temperature",
                "0",
            ])
            assert native_cli["token_ids"] == native_cpp["token_ids"]
            assert native_cli["text"] == native_cpp["text"]
    mark_loaded()
    with evidence_stage("reference"):
        _check_real_tokenizer_parity(build_dir, model_dir, prompt)
        reference = _reference(model_dir, feed, maximum, num_loops)

    native_ids, native_text = native_cpp["token_ids"], native_cpp["text"]
    reference_ids, reference_text = reference["token_ids"], reference["text"]
    record_evidence("native", {"text": native_text, "token_ids": native_ids})
    record_evidence("reference", {"reference_text": reference_text, "reference_ids": reference_ids})
    record_evidence("thresholds", {"token_ids": "exact", "text": "exact"})
    _record_text_diagnostics(native_ids, reference_ids)
    assert native_ids == reference_ids
    assert native_text == reference_text
    assert native_text.strip() == case["expected"]
