# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, SDK, and official-reference E2E tests for I-BERT.

Compares native FP32 and FP16 TensorRT bundles for ``kssteven/ibert-roberta-base``
against Hugging Face Transformers ``AutoModelForMaskedLM`` (``IBertForMaskedLM``)
and ``AutoTokenizer``. Note that Transformers 5.2.0 skips binding
``lm_head.decoder.bias`` to ``lm_head.bias`` when both ``word_embeddings.weight``
and ``lm_head.decoder.weight`` appear in the checkpoint, leaving
``lm_head.decoder.bias`` uninitialized; the reference loader explicitly binds
``lm_head.decoder.bias = lm_head.bias`` per ``IBertForMaskedLM._tied_weights_keys``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_enabled, evidence_stage, record_evidence

FAMILY = "ibert"
TASKS = frozenset({"masked_text_to_token_scores"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"

# Measured on 1x NVIDIA B300 (TensorRT 11.4.0.106, Transformers 5.2.0):
# - Healthy FP32 across 4 checkpoint cases: max abs logit error 2.48e-5 to 4.91e-5
#   (0-based position-ID defect on the same checkpoint: 12.0004).
# - Healthy FP16 across 2 checkpoint cases: max abs logit error 5.41e-3 to 6.91e-3
#   (0-based position-ID defect on the same checkpoint: 12.0027).
_FP32_LOGIT_ATOL = 5e-3
_FP16_LOGIT_ATOL = 5e-2


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result: dict[str, tuple[Path, dict, dict]] = {}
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


def _selectors(config, option: str) -> set[str]:
    return {
        item.strip()
        for raw in config.getoption(option) or ()
        for item in str(raw).split(",")
        if item.strip()
    }


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    models = _selectors(metafunc.config, "--e2e-model")
    models_file = metafunc.config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _selectors(metafunc.config, "--e2e-testcase")

    if not models and not cases:
        metafunc.parametrize(
            "case_name",
            [
                pytest.param(name, marks=pytest.mark.skip(reason="Explicit E2E selector required"))
                for name in sorted(CASES)
            ],
        )
        return

    manifest_names = {m["name"] for _, m, _ in CASES.values()}
    family_tokens = {FAMILY} | manifest_names | set(CASES)
    selected_cases = sorted(
        name
        for name, (_, manifest, _) in CASES.items()
        if (not models or models.intersection({FAMILY, manifest["name"], name}))
        and (not cases or name in cases)
    )
    if models.intersection(family_tokens) and not selected_cases:
        raise pytest.UsageError("I-BERT E2E selectors matched no I-BERT testcases")

    params: list = selected_cases if selected_cases else ([None] if (not models and cases) else [])
    metafunc.parametrize("case_name", params)


def _validate_selection(selection: str | None, request) -> None:
    requested = _selectors(request.config, "--e2e-testcase")
    if requested and not request.config.getoption("--e2e-model") and not request.config.getoption(
        "--e2e-models-file"
    ):
        collected = set(getattr(request.session, "_ibert_collected_e2e_names", ()))
        for item in request.session.items:
            if not (getattr(item, "originalname", "") or "").endswith("e2e"):
                continue
            callspec = getattr(item, "callspec", None)
            if callspec is None:
                continue
            if isinstance(callspec.id, str) and callspec.id:
                collected.add(callspec.id)
            for key in ("case_name", "case", "testcase"):
                value = callspec.params.get(key)
                if isinstance(value, str) and value:
                    collected.add(value)
        missing = requested - collected
        if missing:
            pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if selection is not None:
        return
    pytest.skip("Selected E2E cases belong to another collected family")


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _model_dir(manifest: dict) -> Path:
    explicit = os.environ.get("TRTMC_IBERT_MODEL_DIR")
    if explicit:
        return _required_path(explicit, "TRTMC_IBERT_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest.get("hf_revision"),
            local_files_only=True,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires cached checkpoint {manifest['hf_id']}@{manifest.get('hf_revision')}"
        ) from error
    return Path(snapshot)


def _runtime() -> tuple[Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} E2E requires CUDA"
    return binary, runtime_root


def _run_cmd(command: list[str], runtime_root: Path) -> str:
    env = dict(os.environ)
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{runtime_root}:{existing}" if existing else str(runtime_root)
    result = subprocess.run(command, text=True, capture_output=True, timeout=180, check=False, env=env)
    assert result.returncode == 0, f"Command failed ({result.returncode}): {command}\nSTDERR:\n{result.stderr}"
    return result.stdout


def _cli_json(binary: Path, runtime_root: Path, bundle: Path, *extra: str) -> dict:
    cmd = [
        str(binary),
        "encode",
        str(bundle),
        "--runtime-root",
        str(runtime_root),
        "--task",
        "masked_text_to_token_scores",
        *extra,
    ]
    record_evidence("commands", {"argv": cmd})
    output = _run_cmd(cmd, runtime_root)
    return json.loads(output)


def _load_reference(model_dir: Path):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(model_dir, local_files_only=True).eval()
    # Transformers 5.2.0 leaves lm_head.decoder.bias uninitialized when both
    # word_embeddings.weight and lm_head.decoder.weight exist in pytorch_model.bin.
    model.lm_head.decoder.bias = model.lm_head.bias
    return tokenizer, model


_BUNDLES: dict[str, Path] = {}
_REFERENCES: dict[Path, tuple] = {}


@pytest.fixture(scope="module")
def bundle_for(tmp_path_factory):
    def get(manifest: dict) -> Path:
        name = manifest["name"]
        if name not in _BUNDLES:
            out = tmp_path_factory.mktemp(name) / manifest["bundle"]
            build(
                BuildRequest(
                    model_dir=_model_dir(manifest),
                    output_path=out,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    max_sequence_length=manifest.get("max_sequence_length"),
                    max_batch_size=int(manifest.get("max_batch_size", 1)),
                    tensor_parallel_size=int(manifest["tensor_parallel_size"]),
                )
            )
            _BUNDLES[name] = out
        return _BUNDLES[name]

    return get


def _reference_for(model_dir: Path):
    if model_dir not in _REFERENCES:
        _REFERENCES[model_dir] = _load_reference(model_dir)
    return _REFERENCES[model_dir]


def _format_top_predictions(tokenizer, logits: np.ndarray, positions: list[int], top_k: int = 3) -> str:
    lines = []
    for row_idx, pos in enumerate(positions):
        row = logits[row_idx]
        top_ids = np.argsort(row)[::-1][:top_k]
        entries = ", ".join(
            f"{tokenizer.decode([int(tid)])!r} ({float(row[tid]):.2f})" for tid in top_ids
        )
        lines.append(f"pos {pos}: {entries}")
    return " | ".join(lines)


@pytest.mark.gpu
@pytest.mark.trt
def test_e2e(case_name: str | None, request, tmp_path: Path, bundle_for) -> None:
    import torch

    _validate_selection(case_name, request)
    assert case_name is not None
    _, manifest, case = CASES[case_name]
    binary, runtime_root = _runtime()
    model_dir = _model_dir(manifest)
    bundle = bundle_for(manifest)
    tokenizer, reference = _reference_for(model_dir)

    precision = manifest["precision"]
    atol = _FP32_LOGIT_ATOL if precision == "fp32" else _FP16_LOGIT_ATOL

    if "text" in case:
        text = str(case["text"])
        framed_here = True
        ref_ids = list(tokenizer(text, add_special_tokens=True)["input_ids"])
        cli_args = ("--text", text)
        prompt_file = tmp_path / "prompt.txt"
        prompt_file.write_text(text, encoding="utf-8")
        input_evidence = {"prompt": text, "prompt_file": prompt_file, "token_ids": ref_ids}
    else:
        framed_here = False
        ref_ids = [int(v) for v in case["token_ids"]]
        ids_json = json.dumps(ref_ids)
        cli_args = ("--token-ids", ids_json)
        ids_file = tmp_path / "token_ids.json"
        ids_file.write_text(ids_json, encoding="utf-8")
        decoded_preview = tokenizer.decode(ref_ids, skip_special_tokens=False)
        input_evidence = {
            "prompt": decoded_preview,
            "token_ids": ref_ids,
            "token_ids_file": ids_file,
        }

    mask_positions = [i for i, tid in enumerate(ref_ids) if tid == tokenizer.mask_token_id]
    expected_positions = mask_positions if mask_positions else list(range(len(ref_ids)))
    record_evidence("inputs", {**input_evidence, "selected_positions": expected_positions})
    record_evidence(
        "checkpoint", {"hf_id": manifest["hf_id"], "hf_revision": manifest["hf_revision"]}
    )

    with evidence_stage("native"):
        payload = _cli_json(binary, runtime_root, bundle, *cli_args)

    assert payload["score_kind"] == "logit"
    assert payload["axes"] == ["selected_position", "vocabulary_id"]
    assert payload["vocabulary_id"] == FAMILY
    assert payload["shape"] == [len(expected_positions), reference.config.vocab_size]
    positions = payload["positions"]
    assert [int(p["token_index"]) for p in positions] == expected_positions
    assert [int(p["token_id"]) for p in positions] == [ref_ids[i] for i in expected_positions]
    for p in positions:
        idx = int(p["token_index"])
        inserted = framed_here and idx in (0, len(ref_ids) - 1)
        assert int(p["input_index"]) == (-1 if inserted else 0)

    native = np.asarray(payload["logits"], dtype=np.float32).reshape(payload["shape"])
    assert np.isfinite(native).all()

    with evidence_stage("reference"):
        prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32
        prev_tf32_cu = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            with torch.inference_mode():
                ref_tensor = torch.tensor([ref_ids], dtype=torch.long)
                ref_logits = reference(input_ids=ref_tensor).logits[0, expected_positions].numpy()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cu
    assert ref_logits.shape == native.shape
    assert np.isfinite(ref_logits).all()

    native_path = tmp_path / "native_logits.npy"
    reference_path = tmp_path / "reference_logits.npy"
    np.save(native_path, native)
    np.save(reference_path, ref_logits)

    native_top = [int(v) for v in native.argmax(axis=1)]
    ref_top = [int(v) for v in ref_logits.argmax(axis=1)]
    if evidence_enabled():
        record_evidence(
            "native",
            {
                "text": _format_top_predictions(tokenizer, native, expected_positions),
                "token_ids": native_top,
                "logits": native_path,
            },
        )
        record_evidence(
            "reference",
            {
                "reference_text": _format_top_predictions(tokenizer, ref_logits, expected_positions),
                "reference_ids": ref_top,
                "logits": reference_path,
            },
        )

    max_abs_err = float(np.max(np.abs(native - ref_logits)))
    top1_matches = sum(a == b for a, b in zip(native_top, ref_top, strict=True))
    checks = [
        {
            "name": "max_abs_logit_error",
            "label": f"Max absolute logit error ({precision})",
            "scope": "independent_reference",
            "actual": max_abs_err,
            "operator": "<=",
            "expected": atol,
            "passed": max_abs_err <= atol,
        },
        {
            "name": "top1_agreement",
            "label": "Positions with matching top-1 token",
            "scope": "independent_reference",
            "actual": top1_matches,
            "operator": "==",
            "expected": len(expected_positions),
            "passed": top1_matches == len(expected_positions),
        },
    ]
    record_evidence(
        "reference_comparison",
        {
            "label": f"IBertForMaskedLM {precision} logits",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_path,
            "reference": reference_path,
            "checks": checks,
        },
    )
    assert max_abs_err <= atol, f"{case_name}: max_abs_err={max_abs_err:.6g} > {atol}"
    assert native_top == ref_top, f"{case_name}: top-1 mismatch {native_top} != {ref_top}"

    # On text cases, also verify public C and C++ SDK consumers match CLI output bit-for-bit.
    if "text" in case and os.environ.get("TRTMC_NATIVE_BUILD_DIR"):
        build_dir = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
        cli_logits = native.reshape(-1)
        for lang in ("c", "cpp"):
            consumer = build_dir / f"test_{FAMILY}_sdk_{lang}"
            assert consumer.is_file(), f"missing SDK consumer binary: {consumer}"
            raw = _run_cmd([str(consumer), str(bundle), str(runtime_root), str(case["text"])], runtime_root)
            sdk_out = json.loads(raw.strip().splitlines()[-1])
            assert sdk_out["shape"] == payload["shape"]
            assert sdk_out["vocabulary_id"] == payload["vocabulary_id"]
            assert [
                (p["token_id"], p["token_index"], p["input_index"]) for p in sdk_out["positions"]
            ] == [(p["token_id"], p["token_index"], p["input_index"]) for p in payload["positions"]]
            sdk_logits = np.asarray(sdk_out["logits"], dtype=np.float32)
            assert np.array_equal(sdk_logits, cli_logits), f"{case_name}: sdk_{lang} differed from CLI"

    print(
        f"{case_name} ({precision}): max_abs_err={max_abs_err:.6g}, "
        f"top1={[tokenizer.decode([t]) for t in native_top[:4]]}"
    )
