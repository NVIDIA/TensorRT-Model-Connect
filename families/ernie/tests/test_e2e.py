# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, SDK, and Transformers parity E2E for ERNIE."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, record_evidence
from tools.variant_coverage import covers_variant

FAMILY = "ernie"
MANIFEST_PATHS = sorted((Path(__file__).parent / "manifests").glob("*.json"))
MANIFESTS = {path.name: json.loads(path.read_text(encoding="utf-8")) for path in MANIFEST_PATHS}
# Case name -> (manifest file name, case).
CASES = {
    case["name"]: (source, case)
    for source, manifest in MANIFESTS.items()
    for case in manifest["testcases"]
}
EMB_TASK = "text_to_embedding"
POOL_TASK = "text_to_pooled_features"
TOKEN_TASK = "text_to_token_features"

# FP32 strongly-typed TRT vs FP32 Transformers (TF32 disabled) bounds;
# calibrated against healthy runs and negative controls (swapped sentences / CLS vs mean).
# A case may set its own bounds (``max_relative_l2``, ``min_cosine``, ``max_pair_cosine_delta``).
MAX_RELATIVE_L2 = 1e-3
MIN_COSINE = 0.99999
MAX_PAIR_COSINE_DELTA = 1e-4


def _selectors(values) -> set[str]:
    return {item.strip() for value in values or [] for item in str(value).split(",") if item.strip()}


def _variant(manifest) -> tuple[str, str]:
    return manifest["precision"], manifest.get("quantization") or "none"


def _resolve_selection(models: set[str], cases: set[str], variant=None) -> list[str]:
    owned = {FAMILY, *(manifest["name"] for manifest in MANIFESTS.values()), *CASES}
    matched = [
        name
        for name, (source, _) in CASES.items()
        if (variant is None or _variant(MANIFESTS[source]) == variant)
        and (not models or name in models or {FAMILY, MANIFESTS[source]["name"]} & models)
        and (not cases or name in cases)
    ]
    if not matched and models & owned and variant is None:
        raise pytest.UsageError("The explicit ERNIE model and testcase selection matched no cases")
    return matched


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _selectors(config.getoption("--e2e-model"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    cases = _selectors(config.getoption("--e2e-testcase"))
    # Each E2E test covers the cases of the manifests of its variant.
    variant = getattr(metafunc.function, "trtmc_variant", None)
    matched = _resolve_selection(models, cases, variant)
    enabled = bool(models or cases)
    params = matched if enabled else []
    metafunc.parametrize("case_name", params or [None])


def _known_testcases(items) -> set[str]:
    known: set[str] = set()
    for item in items:
        name = getattr(item, "originalname", "") or ""
        if name.startswith("test_") and name.endswith("e2e") and hasattr(item, "callspec"):
            case = item.callspec.params.get("case_name")
            if isinstance(case, str) and case:
                known.add(case)
    return known


def _required_path(variable: str) -> Path:
    value = os.environ.get(variable)
    assert value, f"selected ERNIE E2E requires {variable}"
    path = Path(value).resolve()
    assert path.exists(), f"selected ERNIE E2E cannot find {variable}: {path}"
    return path


@contextmanager
def _disable_tf32():
    import torch

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _checkpoint(manifest) -> Path:
    explicit = os.environ.get("TRTMC_ERNIE_MODEL_DIR")
    if explicit:
        path = Path(explicit).resolve()
        assert path.is_dir(), f"TRTMC_ERNIE_MODEL_DIR does not exist: {path}"
        return path
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    )


@pytest.fixture(scope="module")
def checkpoint() -> Path:
    return _checkpoint(next(iter(MANIFESTS.values())))


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """One bundle per manifest, built on first use."""
    built: dict[str, Path] = {}

    def bundle(source: str) -> Path:
        if source not in built:
            manifest = MANIFESTS[source]
            path = tmp_path_factory.mktemp("ernie_bundle") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=_checkpoint(manifest),
                        output_path=path,
                        family=FAMILY,
                        task=manifest["task"],
                        precision=manifest["precision"],
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                        quantization=manifest.get("quantization"),
                    )
                )
            built[source] = path
        return built[source]

    return bundle


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import AutoTokenizer, ErnieModel

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = ErnieModel.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, dtype=torch.float32
    ).eval()
    return tokenizer, model


def _run_json(program: Path, args: list[str], runtime_root: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        part for part in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if part
    )
    completed = subprocess.run(
        [str(program.absolute()), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    lines = [line for line in completed.stdout.splitlines() if line.lstrip().startswith("{")]
    assert lines, f"{program.name} produced no JSON: {completed.stdout[-500:]} {completed.stderr[-500:]}"
    return json.loads(lines[-1])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    assert denom > 0.0
    return float(np.dot(a64, b64) / denom)


def _compare_arrays(
    tmp_path: Path,
    slug: str,
    label: str,
    actual: np.ndarray,
    expected: np.ndarray,
    bounds: tuple[float, float] = (MAX_RELATIVE_L2, MIN_COSINE),
):
    max_relative_l2, min_cosine = bounds
    assert actual.shape == expected.shape and actual.size > 0
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    actual_rows = np.atleast_2d(actual).astype(np.float64)
    expected_rows = np.atleast_2d(expected).astype(np.float64)
    ref_norms = np.linalg.norm(expected_rows, axis=1)
    act_norms = np.linalg.norm(actual_rows, axis=1)
    assert np.all(ref_norms > 0) and np.all(act_norms > 0)
    rel_l2 = float(np.max(np.linalg.norm(actual_rows - expected_rows, axis=1) / ref_norms))
    min_cos = float(np.min(np.sum(actual_rows * expected_rows, axis=1) / (act_norms * ref_norms)))
    print(f"ERNIE {label}: max_row_relative_l2={rel_l2:.6g} min_row_cosine={min_cos:.8f}")

    native_file = tmp_path / f"{slug}_native.npy"
    reference_file = tmp_path / f"{slug}_reference.npy"
    np.save(native_file, actual)
    np.save(reference_file, expected)
    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": [
                {
                    "name": "max_row_relative_l2",
                    "label": "Maximum relative L2 across feature rows",
                    "scope": "independent_reference",
                    "actual": rel_l2,
                    "operator": "<=",
                    "expected": max_relative_l2,
                    "passed": rel_l2 <= max_relative_l2,
                },
                {
                    "name": "min_row_cosine",
                    "label": "Minimum cosine similarity across feature rows",
                    "scope": "independent_reference",
                    "actual": min_cos,
                    "operator": ">=",
                    "expected": min_cosine,
                    "passed": min_cos >= min_cosine,
                },
            ],
        },
    )
    assert rel_l2 <= max_relative_l2, f"{label} max relative L2={rel_l2}"
    assert min_cos >= min_cosine, f"{label} min cosine={min_cos}"


@pytest.mark.gpu
@covers_variant(precision="fp32")
def test_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16")
def test_fp16_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


@pytest.mark.gpu
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_reference_e2e(case_name, request, tmp_path):
    _check_case(case_name, request, tmp_path)


def _check_case(case_name, request, tmp_path):
    if case_name is None:
        selected = _selectors(request.config.getoption("--e2e-testcase"))
        if (
            selected
            and not _selectors(request.config.getoption("--e2e-model"))
            and not request.config.getoption("--e2e-models-file")
        ):
            known = _known_testcases(request.session.items)
            assert selected <= known, f"Unknown E2E testcase(s): {sorted(selected - known)}"
        pytest.skip("ERNIE E2E requires explicit selection")

    import torch

    assert torch.cuda.is_available(), "selected ERNIE E2E requires a CUDA GPU"
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()

    source, case = CASES[case_name]
    manifest = MANIFESTS[source]
    sentences: list[str] = list(case["sentences"])
    record_evidence(
        "inputs", {"prompt": " | ".join(sentences), "sentences": sentences, "source": source}
    )

    tokenizer, ref_model = request.getfixturevalue("reference")
    bundle_path = request.getfixturevalue("bundles")(source)

    ref_ids_list: list[list[int]] = []
    ref_embeddings: list[np.ndarray] = []
    ref_poolers: list[np.ndarray] = []
    ref_tokens: list[np.ndarray] = []
    with evidence_stage("reference"), _disable_tf32(), torch.inference_mode():
        for sentence in sentences:
            encoded = tokenizer(sentence, return_tensors="pt")
            ids = encoded["input_ids"][0].tolist()
            assert len(ids) <= manifest["max_sequence_length"]
            outputs = ref_model(**encoded)
            hidden = outputs.last_hidden_state[0].cpu().numpy().astype(np.float32)
            pooled = outputs.pooler_output[0].cpu().numpy().astype(np.float32)
            emb = hidden.astype(np.float64).mean(axis=0).astype(np.float32)
            ref_ids_list.append(ids)
            ref_tokens.append(hidden)
            ref_poolers.append(pooled)
            ref_embeddings.append(emb)

    native_ids_list: list[list[int]] = []
    native_embeddings: list[np.ndarray] = []
    native_poolers: list[np.ndarray] = []
    native_tokens: list[np.ndarray] = []
    with evidence_stage("native"):
        for idx, sentence in enumerate(sentences):
            emb_json = _run_json(
                binary,
                ["embed", str(bundle_path), "--runtime-root", str(runtime_root), "--text", sentence],
                runtime_root,
            )
            assert emb_json["pooling"] == "mean" and emb_json["normalization"] == "none"
            native_embeddings.append(np.asarray(emb_json["values"], dtype=np.float32))

            pool_json = _run_json(
                binary,
                [
                    "encode",
                    str(bundle_path),
                    "--runtime-root",
                    str(runtime_root),
                    "--task",
                    POOL_TASK,
                    "--text",
                    sentence,
                ],
                runtime_root,
            )
            assert pool_json["task"] == POOL_TASK
            assert pool_json["pooling"] == "cls" and pool_json["normalization"] == "none"
            native_poolers.append(np.asarray(pool_json["values"], dtype=np.float32))

            tok_json = _run_json(
                binary,
                [
                    "encode",
                    str(bundle_path),
                    "--runtime-root",
                    str(runtime_root),
                    "--task",
                    TOKEN_TASK,
                    "--text",
                    sentence,
                ],
                runtime_root,
            )
            assert tok_json["task"] == TOKEN_TASK
            n_ids = [item["token_id"] for item in tok_json["tokens"]]
            assert n_ids == ref_ids_list[idx]
            assert [item["input_index"] for item in tok_json["tokens"]] == [
                -1,
                *([0] * (len(n_ids) - 2)),
                -1,
            ]
            assert [item["token_index"] for item in tok_json["tokens"]] == list(range(len(n_ids)))
            assert tok_json["shape"] == [len(n_ids), 768]
            native_ids_list.append(n_ids)
            native_tokens.append(
                np.asarray(tok_json["values"], dtype=np.float32).reshape(len(n_ids), 768)
            )

        # Verify pre-tokenized input matches text-tokenized output identically.
        raw_tok = _run_json(
            binary,
            [
                "encode",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--task",
                TOKEN_TASK,
                "--token-ids",
                json.dumps(ref_ids_list[0]),
            ],
            runtime_root,
        )
        assert [item["token_id"] for item in raw_tok["tokens"]] == ref_ids_list[0]
        assert [item["input_index"] for item in raw_tok["tokens"]] == [0] * len(ref_ids_list[0])
        np.testing.assert_allclose(
            np.asarray(raw_tok["values"], dtype=np.float32).reshape(-1, 768),
            native_tokens[0],
            rtol=1e-6,
            atol=1e-7,
        )

        # Verify public C and C++ SDK consumers match CLI outputs across all three Tasks.
        for lang in ("c", "cpp"):
            consumer = native_build / f"test_{FAMILY}_sdk_{lang}"
            assert consumer.is_file(), f"missing public {lang} SDK consumer: {consumer}"
            sdk_json = _run_json(
                consumer, [str(bundle_path), str(runtime_root), sentences[0]], runtime_root
            )
            assert sdk_json["token_ids"] == ref_ids_list[0]
            assert sdk_json["token_shape"] == [len(ref_ids_list[0]), 768]
            np.testing.assert_allclose(
                np.asarray(sdk_json["embedding"], dtype=np.float32),
                native_embeddings[0],
                rtol=1e-6,
                atol=1e-7,
            )
            np.testing.assert_allclose(
                np.asarray(sdk_json["pooled"], dtype=np.float32),
                native_poolers[0],
                rtol=1e-6,
                atol=1e-7,
            )
            np.testing.assert_allclose(
                np.asarray(sdk_json["token_values"], dtype=np.float32).reshape(-1, 768),
                native_tokens[0],
                rtol=1e-6,
                atol=1e-7,
            )

    native_emb_mat = np.stack(native_embeddings, axis=0)
    ref_emb_mat = np.stack(ref_embeddings, axis=0)
    native_pool_mat = np.stack(native_poolers, axis=0)
    ref_pool_mat = np.stack(ref_poolers, axis=0)
    native_tok_mat = np.concatenate(native_tokens, axis=0)
    ref_tok_mat = np.concatenate(ref_tokens, axis=0)

    native_summary: dict[str, object] = {
        "token_ids": native_ids_list[0],
        "embeddings": native_emb_mat,
        "pooler_output": native_pool_mat,
    }
    ref_summary: dict[str, object] = {
        "reference_ids": ref_ids_list[0],
        "embeddings": ref_emb_mat,
        "pooler_output": ref_pool_mat,
    }
    if len(sentences) >= 3:
        native_pair_cos = _cosine(native_embeddings[0], native_embeddings[1])
        native_unrel_cos = _cosine(native_embeddings[0], native_embeddings[2])
        ref_pair_cos = _cosine(ref_embeddings[0], ref_embeddings[1])
        ref_unrel_cos = _cosine(ref_embeddings[0], ref_embeddings[2])
        native_summary["paraphrase_cosine"] = native_pair_cos
        native_summary["unrelated_cosine"] = native_unrel_cos
        ref_summary["paraphrase_cosine"] = ref_pair_cos
        ref_summary["unrelated_cosine"] = ref_unrel_cos
        assert native_pair_cos > native_unrel_cos + 0.3
        pair_delta = case.get("max_pair_cosine_delta", MAX_PAIR_COSINE_DELTA)
        assert abs(native_pair_cos - ref_pair_cos) < pair_delta
        assert abs(native_unrel_cos - ref_unrel_cos) < pair_delta

    record_evidence("native", native_summary)
    record_evidence("reference", ref_summary)

    bounds = (
        case.get("max_relative_l2", MAX_RELATIVE_L2),
        case.get("min_cosine", MIN_COSINE),
    )
    for slug, label, actual, expected in (
        ("embeddings", "Mean-pooled sentence embeddings", native_emb_mat, ref_emb_mat),
        ("pooler", "ErniePooler CLS output", native_pool_mat, ref_pool_mat),
        ("tokens", "Token hidden states", native_tok_mat, ref_tok_mat),
    ):
        _compare_arrays(tmp_path, slug, label, actual, expected, bounds)
