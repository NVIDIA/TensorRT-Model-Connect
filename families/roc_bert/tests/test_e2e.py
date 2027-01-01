# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native-runtime, C/C++ SDK, and Transformers parity E2E for RoCBert."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import zlib

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import evidence_stage, mark_loaded, record_evidence
from tools.variant_coverage import covers_variant

from families.roc_bert.tests.conftest import (
    _known_testcases,
    _models_from_file,
    _selectors,
)

FAMILY = "roc_bert"
MANIFEST_DIR = Path(__file__).parent / "manifests"
MANIFESTS = {
    manifest["name"]: manifest
    for manifest in (
        json.loads(path.read_text(encoding="utf-8")) for path in sorted(MANIFEST_DIR.glob("*.json"))
    )
}
# The FP32 manifest pins the checkpoint; every manifest uses the same Hub revision.
MANIFEST = MANIFESTS["roc-bert-base-zh"]
CASES = {
    case["name"]: (manifest, case)
    for manifest in MANIFESTS.values()
    for case in manifest["testcases"]
}
MLM_TASK = "masked_text_to_token_scores"
POOL_TASK = "text_to_pooled_features"
TOKEN_TASK = "text_to_token_features"

# Calibrated on 1x NVIDIA B300 in CUDA 13.4 / TensorRT 11.4 / torch 2.12 /
# transformers 5.2.0 across 34 comparisons (3 premerge prompts, 58 framed token rows +
# 66 raw-ID rows + 3 contrastive pooler vectors):
#   healthy worst-case: max_abs_logit_diff = 3.34e-5, max_row_relative_l2 = 1.75e-6,
#                       min_row_cosine = 0.9999999999985, contrastive margin = 0.2940;
#   defective controls (3 premerge prompts):
#     zeroing shape/pronunciation modalities -> max_abs_logit_diff = 28.92,
#       max_row_relative_l2 = 0.4348, min_row_cosine = 0.4475;
#     dropping final encoder layer -> max_abs_logit_diff = 43.65,
#       max_row_relative_l2 = 0.5000, min_row_cosine = 0.6525.
MAX_LOGIT_ABS_DIFF = 1e-3
MAX_RELATIVE_L2 = 1e-3
MIN_COSINE = 0.99999
# The FP32 bounds above; an fp16 or quantized manifest states its own in "thresholds".
DEFAULT_LIMITS = {
    "max_logit_abs_diff": MAX_LOGIT_ABS_DIFF,
    "max_relative_l2": MAX_RELATIVE_L2,
    "min_cosine": MIN_COSINE,
    "min_top1_agreement": 1.0,
    "max_contrastive_cosine_drift": 1e-4,
}


def _limits(manifest: dict) -> dict[str, float]:
    extra = manifest.get("thresholds", {})
    unknown = set(extra) - set(DEFAULT_LIMITS)
    assert not unknown, f"unknown RoCBert E2E thresholds: {sorted(unknown)}"
    return {**DEFAULT_LIMITS, **{key: float(value) for key, value in extra.items()}}


def _resolve_selection(models: set[str], cases: set[str]) -> list[str]:
    owned = {FAMILY, *MANIFESTS, *CASES}
    matched = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or name in models or {FAMILY, manifest["name"]} & models)
        and (not cases or name in cases)
    ]
    if not matched and models & owned:
        raise pytest.UsageError(
            "The explicit RoCBert model and testcase selection matched no cases"
        )
    return matched


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    config = metafunc.config
    models = _selectors(config.getoption("--e2e-model"), "--e2e-model") | _models_from_file(
        config.getoption("--e2e-models-file")
    )
    cases = _selectors(config.getoption("--e2e-testcase"), "--e2e-testcase")
    matched = _resolve_selection(models, cases)
    enabled = bool(models or cases)
    params = matched if enabled else []
    metafunc.parametrize("case_name", params or [None])


def _required_path(variable: str) -> Path:
    value = os.environ.get(variable)
    assert value, f"selected RoCBert E2E requires {variable}"
    path = Path(value).resolve()
    assert path.exists(), f"selected RoCBert E2E cannot find {variable}: {path}"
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


@pytest.fixture(scope="module")
def checkpoint() -> Path:
    explicit = os.environ.get("TRTMC_ROC_BERT_MODEL_DIR")
    if explicit:
        path = Path(explicit).resolve()
        assert path.is_dir(), f"TRTMC_ROC_BERT_MODEL_DIR does not exist: {path}"
        return path
    from huggingface_hub import snapshot_download

    try:
        return Path(
            snapshot_download(
                repo_id=MANIFEST["hf_id"],
                revision=MANIFEST["hf_revision"],
                local_files_only=True,
            )
        )
    except Exception as error:
        raise RuntimeError(
            f"Offline Hugging Face cache miss for {MANIFEST['hf_id']} @ {MANIFEST['hf_revision']}; "
            "populate the local cache or set TRTMC_ROC_BERT_MODEL_DIR "
            "(see families/roc_bert/README.md)."
        ) from error


@pytest.fixture(scope="module")
def bundles(request, tmp_path_factory):
    """Build each manifest's bundle once, on first use."""
    built: dict[str, Path] = {}

    def get(manifest: dict) -> Path:
        if manifest["name"] not in built:
            model_dir = request.getfixturevalue("checkpoint")
            path = tmp_path_factory.mktemp("roc_bert_bundle") / manifest["bundle"]
            with evidence_stage("build"):
                build(
                    BuildRequest(
                        model_dir=model_dir,
                        output_path=path,
                        family=FAMILY,
                        task=manifest["task"],
                        precision=manifest["precision"],
                        quantization=manifest.get("quantization"),
                        max_sequence_length=manifest["max_sequence_length"],
                        tensor_parallel_size=manifest["tensor_parallel_size"],
                    )
                )
            built[manifest["name"]] = path
        return built[manifest["name"]]

    return get


PINNED_WEIGHTS_BYTES = 471594271
PINNED_WEIGHTS_CRC32 = 0xA9A2F362


@pytest.fixture(scope="module")
def reference(checkpoint):
    import torch
    from transformers import (
        RoCBertConfig as HfRoCBertConfig,
        RoCBertForPreTraining,
        RoCBertTokenizer,
    )

    from families.roc_bert.checkpoint import load_weights as load_validated_weights
    from families.roc_bert.config import (
        load_config as load_validated_config,
        load_tokenizer as load_validated_tokenizer,
    )

    validated_cfg = load_validated_config(checkpoint)
    validated_tok = load_validated_tokenizer(checkpoint, validated_cfg)
    validated_arrays = load_validated_weights(checkpoint, validated_cfg)

    raw_cfg = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    raw_tok_cfg = json.loads((checkpoint / "tokenizer_config.json").read_text(encoding="utf-8"))
    raw_special_map = (
        json.loads((checkpoint / "special_tokens_map.json").read_text(encoding="utf-8"))
        if "added_tokens_decoder" not in raw_tok_cfg
        and (checkpoint / "special_tokens_map.json").is_file()
        else {}
    )

    weights_path = checkpoint / "pytorch_model.bin"
    crc = 0
    total_bytes = 0
    with weights_path.open("rb") as wf:
        while chunk := wf.read(4 * 1024 * 1024):
            crc = zlib.crc32(chunk, crc)
            total_bytes += len(chunk)
    assert total_bytes == PINNED_WEIGHTS_BYTES and (crc & 0xFFFFFFFF) == PINNED_WEIGHTS_CRC32, (
        f"Unexpected pytorch_model.bin size/CRC-32 for {MANIFEST['hf_id']} @ {MANIFEST['hf_revision']}"
    )

    def _ref_special(role: str, default: str) -> str:
        raw_val = raw_special_map.get(role, raw_tok_cfg.get(role, default))
        return raw_val["content"] if isinstance(raw_val, dict) else str(raw_val)

    tokenizer = RoCBertTokenizer(
        vocab_file=str(checkpoint / "vocab.txt"),
        word_shape_file=str(checkpoint / "word_shape.json"),
        word_pronunciation_file=str(checkpoint / "word_pronunciation.json"),
        do_lower_case=bool(raw_tok_cfg.get("do_lower_case", True)),
        do_basic_tokenize=bool(raw_tok_cfg.get("do_basic_tokenize", True)),
        never_split=raw_tok_cfg.get("never_split"),
        unk_token=_ref_special("unk_token", "[UNK]"),
        sep_token=_ref_special("sep_token", "[SEP]"),
        pad_token=_ref_special("pad_token", "[PAD]"),
        cls_token=_ref_special("cls_token", "[CLS]"),
        mask_token=_ref_special("mask_token", "[MASK]"),
        tokenize_chinese_chars=bool(raw_tok_cfg.get("tokenize_chinese_chars", True)),
        strip_accents=raw_tok_cfg.get("strip_accents"),
    )
    assert tokenizer.mask_token_id == validated_tok.mask_token_id
    assert tokenizer.cls_token_id == validated_tok.cls_token_id
    assert tokenizer.sep_token_id == validated_tok.sep_token_id

    hf_cfg = HfRoCBertConfig(
        vocab_size=int(raw_cfg.get("vocab_size", 30522)),
        hidden_size=int(raw_cfg.get("hidden_size", 768)),
        num_hidden_layers=int(raw_cfg.get("num_hidden_layers", 12)),
        num_attention_heads=int(raw_cfg.get("num_attention_heads", 12)),
        intermediate_size=int(raw_cfg.get("intermediate_size", 3072)),
        hidden_act=str(raw_cfg.get("hidden_act", "gelu")),
        max_position_embeddings=int(raw_cfg.get("max_position_embeddings", 512)),
        type_vocab_size=int(raw_cfg.get("type_vocab_size", 2)),
        layer_norm_eps=float(raw_cfg.get("layer_norm_eps", 1e-12)),
        pad_token_id=int(raw_cfg.get("pad_token_id", 0)),
        enable_pronunciation=bool(raw_cfg.get("enable_pronunciation", True)),
        enable_shape=bool(raw_cfg.get("enable_shape", True)),
        pronunciation_embed_dim=int(raw_cfg.get("pronunciation_embed_dim", 768)),
        pronunciation_vocab_size=int(raw_cfg.get("pronunciation_vocab_size", 910)),
        shape_embed_dim=int(raw_cfg.get("shape_embed_dim", 512)),
        shape_vocab_size=int(raw_cfg.get("shape_vocab_size", 24858)),
        concat_input=bool(raw_cfg.get("concat_input", True)),
        tie_word_embeddings=bool(raw_cfg.get("tie_word_embeddings", True)),
    )
    hf_cfg._attn_implementation = "eager"
    model = RoCBertForPreTraining(hf_cfg).to(dtype=torch.float32)
    raw_ref_sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    filtered_ref_sd = {
        k: v.to(dtype=torch.float32)
        for k, v in raw_ref_sd.items()
        if k not in ("roc_bert.embeddings.position_ids", "roc_bert.embeddings.token_type_ids")
    }
    missing, unexpected = model.load_state_dict(filtered_ref_sd, strict=False)
    assert set(missing) <= {"roc_bert.embeddings.position_ids"}
    assert not unexpected
    model.eval()

    ref_sd = model.state_dict()
    for key, arr in validated_arrays.items():
        assert key in ref_sd, f"Missing reference tensor on pinned checkpoint: {key}"
        ref_arr = ref_sd[key].detach().cpu().to(torch.float32).numpy()
        assert np.array_equal(arr, ref_arr), (
            f"Family checkpoint loader disagrees with Transformers on {key}"
        )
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
    assert lines, (
        f"{program.name} produced no JSON: {completed.stdout[-500:]} {completed.stderr[-500:]}"
    )
    return json.loads(lines[-1])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    assert denom > 0.0
    return float(np.dot(a64, b64) / denom)


def _top5_tokens(tokenizer, row: np.ndarray) -> list[dict[str, object]]:
    indices = np.argsort(-row)[:5]
    return [
        {
            "token": str(tokenizer.convert_ids_to_tokens(int(idx))),
            "token_id": int(idx),
            "logit": round(float(row[int(idx)]), 5),
        }
        for idx in indices
    ]


def _extract_cli_mlm(
    mlm_json: dict,
    expected_ids: list[int],
    expected_positions: list[int],
    vocab_size: int,
    *,
    framed_from_text: bool,
) -> np.ndarray:
    assert mlm_json["task"] == MLM_TASK
    assert mlm_json["vocabulary_id"] == "roc_bert"
    rows = len(expected_positions)
    assert mlm_json["shape"] == [rows, vocab_size]
    assert len(mlm_json["logits"]) == rows * vocab_size
    positions = mlm_json["positions"]
    assert len(positions) == rows
    assert [item["token_index"] for item in positions] == expected_positions
    assert [item["token_id"] for item in positions] == [
        expected_ids[pos] for pos in expected_positions
    ]
    expected_in_idx = [
        -1 if (framed_from_text and (pos == 0 or pos + 1 == len(expected_ids))) else 0
        for pos in expected_positions
    ]
    assert [item["input_index"] for item in positions] == expected_in_idx
    return np.asarray(mlm_json["logits"], dtype=np.float32).reshape(rows, vocab_size)


def _compare_arrays(
    tmp_path: Path,
    slug: str,
    label: str,
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    max_abs_limit: float | None = None,
    extra_checks: list[dict[str, object]] | None = None,
    max_relative_l2: float = MAX_RELATIVE_L2,
    min_cosine: float = MIN_COSINE,
) -> tuple[float, float, float]:
    assert actual.shape == expected.shape and actual.size > 0
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    actual_rows = np.atleast_2d(actual).astype(np.float64)
    expected_rows = np.atleast_2d(expected).astype(np.float64)
    ref_norms = np.linalg.norm(expected_rows, axis=1)
    act_norms = np.linalg.norm(actual_rows, axis=1)
    assert np.all(ref_norms > 0) and np.all(act_norms > 0)
    rel_l2 = float(np.max(np.linalg.norm(actual_rows - expected_rows, axis=1) / ref_norms))
    min_cos = float(np.min(np.sum(actual_rows * expected_rows, axis=1) / (act_norms * ref_norms)))
    max_abs = float(np.max(np.abs(actual_rows - expected_rows)))

    native_file = tmp_path / f"{slug}_native.npy"
    reference_file = tmp_path / f"{slug}_reference.npy"
    np.save(native_file, actual)
    np.save(reference_file, expected)

    checks: list[dict[str, object]] = [
        {
            "name": "max_row_relative_l2",
            "label": "Maximum relative L2 across rows",
            "scope": "independent_reference",
            "actual": rel_l2,
            "operator": "<=",
            "expected": max_relative_l2,
            "passed": rel_l2 <= max_relative_l2,
        },
        {
            "name": "min_row_cosine",
            "label": "Minimum cosine similarity across rows",
            "scope": "independent_reference",
            "actual": min_cos,
            "operator": ">=",
            "expected": min_cosine,
            "passed": min_cos >= min_cosine,
        },
    ]
    if max_abs_limit is not None:
        checks.append(
            {
                "name": "max_abs_logit_diff",
                "label": "Maximum absolute logit difference",
                "scope": "independent_reference",
                "actual": max_abs,
                "operator": "<=",
                "expected": max_abs_limit,
                "passed": max_abs <= max_abs_limit,
            }
        )
    if extra_checks:
        checks.extend(extra_checks)

    record_evidence(
        "reference_comparison",
        {
            "label": label,
            "scope": "independent_reference",
            "enforced": True,
            "native": native_file,
            "reference": reference_file,
            "checks": checks,
        },
    )
    return rel_l2, min_cos, max_abs


def _compare_contract_arrays(
    tmp_path: Path,
    slug: str,
    label: str,
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    max_abs_limit: float = 1e-6,
) -> float:
    assert actual.shape == expected.shape and actual.size > 0
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    max_abs = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    actual_file = tmp_path / f"{slug}_sdk.npy"
    cli_file = tmp_path / f"{slug}_cli.npy"
    np.save(actual_file, actual)
    np.save(cli_file, expected)
    record_evidence(
        "contract_comparison",
        {
            "label": label,
            "scope": "contract",
            "enforced": True,
            "native": actual_file,
            "reference": cli_file,
            "checks": [
                {
                    "name": "max_sdk_vs_cli_abs_diff",
                    "label": "Maximum absolute difference vs CLI output",
                    "scope": "contract",
                    "actual": max_abs,
                    "operator": "<=",
                    "expected": max_abs_limit,
                    "passed": max_abs <= max_abs_limit,
                }
            ],
        },
    )
    return max_abs


@pytest.mark.gpu
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
def test_reference_e2e(case_name, request, tmp_path):
    if case_name is None:
        file_models = _models_from_file(request.config.getoption("--e2e-models-file"))
        selected = _selectors(request.config.getoption("--e2e-testcase"))
        if selected and not _selectors(request.config.getoption("--e2e-model")) and not file_models:
            known = _known_testcases(request.session.items)
            assert selected <= known, f"Unknown E2E testcase(s): {sorted(selected - known)}"
        pytest.skip("RoCBert E2E requires explicit selection")

    import torch

    assert torch.cuda.is_available(), "selected RoCBert E2E requires a CUDA GPU"
    binary = _required_path("TRTMC_BINARY")
    runtime_root = _required_path("TRTMC_RUNTIME_ROOT")
    native_build = _required_path("TRTMC_NATIVE_BUILD_DIR")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()

    manifest, case = CASES[case_name]
    limits = _limits(manifest)
    prompt = str(case["prompt"])
    expected_top1 = case.get("expected_top1")
    contrastive = case.get("contrastive_triplet")
    initial_inputs: dict[str, object] = {"prompt": prompt}
    if contrastive is not None:
        initial_inputs["contrastive_triplet"] = list(contrastive)
    record_evidence("inputs", initial_inputs)

    bundle_path = request.getfixturevalue("bundles")(manifest)
    checkpoint_dir = request.getfixturevalue("checkpoint")
    runtime_cfg = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
    pad_id = int(runtime_cfg.get("pad_token_id", 0))

    # Load and exercise native bundle FIRST so mark_loaded() runs before loading reference weights.
    with evidence_stage("native"):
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
                prompt,
            ],
            runtime_root,
        )
    mark_loaded()

    assert tok_json["task"] == TOKEN_TASK
    native_ids = [item["token_id"] for item in tok_json["tokens"]]
    assert [item["input_index"] for item in tok_json["tokens"]] == [
        -1,
        *([0] * (len(native_ids) - 2)),
        -1,
    ]
    assert [item["token_index"] for item in tok_json["tokens"]] == list(range(len(native_ids)))
    assert tok_json["shape"] == [len(native_ids), 768]
    assert len(tok_json["values"]) == len(native_ids) * 768
    native_hidden = np.asarray(tok_json["values"], dtype=np.float32).reshape(len(native_ids), 768)

    # Include an interior [PAD] token as well as two trailing [PAD] tokens so both metadata and
    # reference attention masking exercise arbitrary pad positions via `tid != pad_id`.
    raw_input_ids = [native_ids[0], pad_id, *native_ids[1:], pad_id, pad_id]
    record_evidence("inputs", {**initial_inputs, "raw_token_ids": raw_input_ids})

    sdk_mlm_by_lang: dict[str, np.ndarray] = {}
    sdk_pool_by_lang: dict[str, np.ndarray] = {}
    sdk_hidden_by_lang: dict[str, np.ndarray] = {}
    c_native: list[np.ndarray] = []

    with evidence_stage("native"):
        mlm_json = _run_json(
            binary,
            [
                "encode",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--task",
                MLM_TASK,
                "--text",
                prompt,
            ],
            runtime_root,
        )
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
                prompt,
            ],
            runtime_root,
        )
        assert pool_json["task"] == POOL_TASK
        assert pool_json["pooling"] == "cls" and pool_json["normalization"] == "none"
        assert len(pool_json["values"]) == 768
        native_pool = np.asarray(pool_json["values"], dtype=np.float32)

        raw_mlm_json = _run_json(
            binary,
            [
                "encode",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--task",
                MLM_TASK,
                "--token-ids",
                json.dumps(raw_input_ids),
            ],
            runtime_root,
        )
        raw_tok_json = _run_json(
            binary,
            [
                "encode",
                str(bundle_path),
                "--runtime-root",
                str(runtime_root),
                "--task",
                TOKEN_TASK,
                "--token-ids",
                json.dumps(raw_input_ids),
            ],
            runtime_root,
        )
        assert [item["token_id"] for item in raw_tok_json["tokens"]] == raw_input_ids
        assert [item["input_index"] for item in raw_tok_json["tokens"]] == [
            0 if tid != pad_id else -2 for tid in raw_input_ids
        ]
        assert raw_tok_json["shape"] == [len(raw_input_ids), 768]
        native_raw_hidden = np.asarray(raw_tok_json["values"], dtype=np.float32).reshape(
            len(raw_input_ids), 768
        )

        sdk_jsons: dict[str, dict] = {}
        for lang in ("c", "cpp"):
            consumer = native_build / f"test_{FAMILY}_sdk_{lang}"
            assert consumer.is_file(), f"missing public {lang} SDK consumer: {consumer}"
            sdk_jsons[lang] = _run_json(
                consumer, [str(bundle_path), str(runtime_root), prompt], runtime_root
            )

        if contrastive is not None:
            c_native = [
                np.asarray(
                    _run_json(
                        binary,
                        [
                            "encode",
                            str(bundle_path),
                            "--runtime-root",
                            str(runtime_root),
                            "--task",
                            POOL_TASK,
                            "--text",
                            sent,
                        ],
                        runtime_root,
                    )["values"],
                    dtype=np.float32,
                )
                for sent in contrastive
            ]

    tokenizer, ref_model = request.getfixturevalue("reference")
    mask_id = int(tokenizer.mask_token_id)

    with evidence_stage("reference"), _disable_tf32(), torch.inference_mode():
        encoded = tokenizer(prompt, return_tensors="pt")
        ref_ids = encoded["input_ids"][0].tolist()
        assert len(ref_ids) <= manifest["max_sequence_length"]
        masked = [i for i, tid in enumerate(ref_ids) if tid == mask_id]
        selected_pos = masked or list(range(len(ref_ids)))

        base_out = ref_model.roc_bert(**encoded)
        mlm_out = ref_model(**encoded)
        ref_mlm = mlm_out.logits[0, selected_pos].cpu().numpy().astype(np.float32)
        ref_hidden = base_out.last_hidden_state[0].cpu().numpy().astype(np.float32)
        ref_pool = base_out.pooler_output[0].cpu().numpy().astype(np.float32)

        ref_top1 = [
            str(tokenizer.convert_ids_to_tokens(int(np.argmax(ref_mlm[row_i]))))
            for row_i in range(ref_mlm.shape[0])
        ]

        raw_attn_mask = [1 if tid != pad_id else 0 for tid in raw_input_ids]
        raw_selected_pos = [i for i, tid in enumerate(raw_input_ids) if tid == mask_id] or [
            i for i, tid in enumerate(raw_input_ids) if tid != pad_id
        ]
        raw_ref_base = ref_model.roc_bert(
            input_ids=torch.tensor([raw_input_ids], dtype=torch.long),
            attention_mask=torch.tensor([raw_attn_mask], dtype=torch.long),
        )
        raw_ref_mlm = ref_model(
            input_ids=torch.tensor([raw_input_ids], dtype=torch.long),
            attention_mask=torch.tensor([raw_attn_mask], dtype=torch.long),
        )
        ref_raw_logits = raw_ref_mlm.logits[0, raw_selected_pos].cpu().numpy().astype(np.float32)
        ref_raw_hidden = raw_ref_base.last_hidden_state[0].cpu().numpy().astype(np.float32)

        c_ref: list[np.ndarray] = []
        if contrastive is not None:
            c_ref = [
                ref_model.roc_bert(**tokenizer(sent, return_tensors="pt"))
                .pooler_output[0]
                .cpu()
                .numpy()
                .astype(np.float32)
                for sent in contrastive
            ]

    ids_exact = 1.0 if native_ids == ref_ids else 0.0
    nat_ids_file = tmp_path / "token_ids_native.npy"
    ref_ids_file = tmp_path / "token_ids_reference.npy"
    np.save(nat_ids_file, np.asarray(native_ids, dtype=np.int32))
    np.save(ref_ids_file, np.asarray(ref_ids, dtype=np.int32))
    record_evidence(
        "reference_comparison",
        {
            "label": "Tokenizer token_ids parity vs Transformers reference",
            "scope": "independent_reference",
            "enforced": True,
            "native": nat_ids_file,
            "reference": ref_ids_file,
            "checks": [
                {
                    "name": "exact_token_id_match",
                    "label": "Exact token ID sequence match",
                    "scope": "independent_reference",
                    "actual": ids_exact,
                    "operator": "==",
                    "expected": 1.0,
                    "passed": ids_exact == 1.0,
                }
            ],
        },
    )
    if not ids_exact:
        record_evidence("native", {"token_ids": native_ids})
        record_evidence("reference", {"reference_ids": ref_ids})
    assert native_ids == ref_ids, f"Token ID mismatch: native={native_ids} vs reference={ref_ids}"
    vocab_size = ref_mlm.shape[1]
    native_mlm = _extract_cli_mlm(
        mlm_json, ref_ids, selected_pos, vocab_size, framed_from_text=True
    )
    native_raw_mlm = _extract_cli_mlm(
        raw_mlm_json,
        raw_input_ids,
        raw_selected_pos,
        vocab_size,
        framed_from_text=False,
    )
    native_top1 = [
        str(tokenizer.convert_ids_to_tokens(int(np.argmax(native_mlm[row_i]))))
        for row_i in range(native_mlm.shape[0])
    ]

    sdk_cli_diffs: list[tuple[str, float]] = []
    for lang, sdk_json in sdk_jsons.items():
        assert sdk_json["token_ids"] == ref_ids
        assert sdk_json["masked_positions"] == selected_pos
        assert sdk_json["masked_shape"] == list(native_mlm.shape)
        assert sdk_json["token_shape"] == [len(ref_ids), 768]
        assert len(sdk_json["masked_logits"]) == int(native_mlm.size)
        assert len(sdk_json["pooled"]) == int(native_pool.size)
        assert len(sdk_json["token_values"]) == int(native_hidden.size)
        sdk_mlm_arr = np.asarray(sdk_json["masked_logits"], dtype=np.float32).reshape(
            native_mlm.shape
        )
        sdk_pool_arr = np.asarray(sdk_json["pooled"], dtype=np.float32)
        sdk_hidden_arr = np.asarray(sdk_json["token_values"], dtype=np.float32).reshape(
            native_hidden.shape
        )
        assert sdk_mlm_arr.shape == native_mlm.shape
        assert sdk_pool_arr.shape == native_pool.shape
        assert sdk_hidden_arr.shape == native_hidden.shape
        sdk_mlm_by_lang[lang] = sdk_mlm_arr
        sdk_pool_by_lang[lang] = sdk_pool_arr
        sdk_hidden_by_lang[lang] = sdk_hidden_arr

    native_decoded = "".join(native_top1)
    ref_decoded = "".join(ref_top1)
    top1_agreement = float(sum(int(a == b) for a, b in zip(native_top1, ref_top1)) / len(ref_top1))

    native_summary: dict[str, object] = {
        "text": native_decoded,
        "predicted_tokens": native_top1,
        "token_ids": native_ids,
        "selected_positions": selected_pos,
        "top5": [
            _top5_tokens(tokenizer, native_mlm[r]) for r in range(min(3, native_mlm.shape[0]))
        ],
    }
    ref_summary: dict[str, object] = {
        "reference_text": ref_decoded,
        "predicted_tokens": ref_top1,
        "reference_ids": ref_ids,
        "selected_positions": selected_pos,
        "top5": [_top5_tokens(tokenizer, ref_mlm[r]) for r in range(min(3, ref_mlm.shape[0]))],
    }
    if expected_top1 is not None:
        native_summary["expected_top1"] = list(expected_top1)
        ref_summary["expected_top1"] = list(expected_top1)

    contrastive_pair: tuple[np.ndarray, np.ndarray, list[dict[str, object]]] | None = None
    nat_margin = 1.0
    cos_drift = 0.0
    if contrastive is not None:
        nat_adv_cos = _cosine(c_native[0], c_native[1])
        nat_unrel_cos = _cosine(c_native[0], c_native[2])
        ref_adv_cos = _cosine(c_ref[0], c_ref[1])
        ref_unrel_cos = _cosine(c_ref[0], c_ref[2])
        nat_margin = nat_adv_cos - nat_unrel_cos
        cos_drift = max(abs(nat_adv_cos - ref_adv_cos), abs(nat_unrel_cos - ref_unrel_cos))
        native_summary["adversarial_clean_pooler_cosine"] = nat_adv_cos
        native_summary["unrelated_pooler_cosine"] = nat_unrel_cos
        ref_summary["adversarial_clean_pooler_cosine"] = ref_adv_cos
        ref_summary["unrelated_pooler_cosine"] = ref_unrel_cos
        contrastive_pair = (
            np.stack(c_native, axis=0),
            np.stack(c_ref, axis=0),
            [
                {
                    "name": "adversarial_vs_unrelated_margin",
                    "label": "Adversarial-clean vs unrelated pooler cosine margin",
                    "scope": "independent_reference",
                    "actual": nat_margin,
                    "operator": ">=",
                    "expected": 1e-4,
                    "passed": nat_margin >= 1e-4,
                },
                {
                    "name": "max_contrastive_cosine_drift",
                    "label": "Maximum pooler cosine drift vs reference",
                    "scope": "independent_reference",
                    "actual": cos_drift,
                    "operator": "<=",
                    "expected": limits["max_contrastive_cosine_drift"],
                    "passed": cos_drift <= limits["max_contrastive_cosine_drift"],
                },
            ],
        )

    record_evidence("native", native_summary)
    record_evidence("reference", ref_summary)

    mlm_extra_checks: list[dict[str, object]] = [
        {
            "name": "top1_agreement",
            "label": "Top-1 predicted token agreement across selected positions",
            "scope": "independent_reference",
            "actual": top1_agreement,
            "operator": ">=",
            "expected": limits["min_top1_agreement"],
            "passed": top1_agreement >= limits["min_top1_agreement"],
        },
    ]
    if expected_top1 is not None:
        want_tokens = list(expected_top1)
        nat_exact = 1.0 if native_top1 == want_tokens else 0.0
        ref_exact = 1.0 if ref_top1 == want_tokens else 0.0
        mlm_extra_checks.extend(
            [
                {
                    "name": "native_expected_top1",
                    "label": "Native top-1 tokens match manifest expected_top1",
                    "scope": "independent_reference",
                    "actual": nat_exact,
                    "operator": "==",
                    "expected": 1.0,
                    "passed": nat_exact == 1.0,
                },
                {
                    "name": "reference_expected_top1",
                    "label": "Reference top-1 tokens match manifest expected_top1",
                    "scope": "independent_reference",
                    "actual": ref_exact,
                    "operator": "==",
                    "expected": 1.0,
                    "passed": ref_exact == 1.0,
                },
            ]
        )

    comparisons: list[tuple[str, float, float, float | None, float]] = []
    rel, cos, diff = _compare_arrays(
        tmp_path,
        "masked_logits",
        "RoCBertOnlyMLMHead vocabulary logits (CLI --text)",
        native_mlm,
        ref_mlm,
        max_abs_limit=limits["max_logit_abs_diff"],
        extra_checks=mlm_extra_checks,
        max_relative_l2=limits["max_relative_l2"],
        min_cosine=limits["min_cosine"],
    )
    comparisons.append(("masked_logits", rel, cos, limits["max_logit_abs_diff"], diff))

    rel, cos, diff = _compare_arrays(
        tmp_path,
        "raw_token_ids_logits",
        "RoCBertOnlyMLMHead vocabulary logits (CLI --token-ids with padding)",
        native_raw_mlm,
        ref_raw_logits,
        max_abs_limit=limits["max_logit_abs_diff"],
        max_relative_l2=limits["max_relative_l2"],
        min_cosine=limits["min_cosine"],
    )
    comparisons.append(("raw_token_ids_logits", rel, cos, limits["max_logit_abs_diff"], diff))

    rel, cos, diff = _compare_arrays(
        tmp_path,
        "raw_token_ids_hidden",
        "RoCBertModel token hidden states (CLI --token-ids including padding rows)",
        native_raw_hidden,
        ref_raw_hidden,
        max_relative_l2=limits["max_relative_l2"],
        min_cosine=limits["min_cosine"],
    )
    comparisons.append(("raw_token_ids_hidden", rel, cos, None, diff))

    for lang, sdk_arr in sdk_mlm_by_lang.items():
        mlm_cli_diff = _compare_contract_arrays(
            tmp_path,
            f"sdk_{lang}_logits_vs_cli",
            f"Public {lang.upper()} SDK vs CLI vocabulary logits",
            sdk_arr,
            native_mlm,
        )
        sdk_cli_diffs.append((f"sdk_{lang}_logits_vs_cli", mlm_cli_diff))
        rel, cos, diff = _compare_arrays(
            tmp_path,
            f"sdk_{lang}_logits",
            f"Public {lang.upper()} SDK vocabulary logits vs Transformers reference",
            sdk_arr,
            ref_mlm,
            max_abs_limit=limits["max_logit_abs_diff"],
            max_relative_l2=limits["max_relative_l2"],
            min_cosine=limits["min_cosine"],
            extra_checks=[
                {
                    "name": "max_sdk_vs_cli_abs_diff",
                    "label": "Maximum absolute difference vs CLI output",
                    "scope": "contract",
                    "actual": mlm_cli_diff,
                    "operator": "<=",
                    "expected": 1e-6,
                    "passed": mlm_cli_diff <= 1e-6,
                }
            ],
        )
        comparisons.append((f"sdk_{lang}_logits", rel, cos, limits["max_logit_abs_diff"], diff))

        pool_cli_diff = _compare_contract_arrays(
            tmp_path,
            f"sdk_{lang}_pooler_vs_cli",
            f"Public {lang.upper()} SDK vs CLI pooler output",
            sdk_pool_by_lang[lang],
            native_pool,
        )
        sdk_cli_diffs.append((f"sdk_{lang}_pooler_vs_cli", pool_cli_diff))
        rel, cos, diff = _compare_arrays(
            tmp_path,
            f"sdk_{lang}_pooler",
            f"Public {lang.upper()} SDK pooler output vs Transformers reference",
            sdk_pool_by_lang[lang],
            ref_pool,
            extra_checks=[
                {
                    "name": "max_sdk_vs_cli_abs_diff",
                    "label": "Maximum absolute difference vs CLI output",
                    "scope": "contract",
                    "actual": pool_cli_diff,
                    "operator": "<=",
                    "expected": 1e-6,
                    "passed": pool_cli_diff <= 1e-6,
                }
            ],
            max_relative_l2=limits["max_relative_l2"],
            min_cosine=limits["min_cosine"],
        )
        comparisons.append((f"sdk_{lang}_pooler", rel, cos, None, diff))

        hid_cli_diff = _compare_contract_arrays(
            tmp_path,
            f"sdk_{lang}_hidden_vs_cli",
            f"Public {lang.upper()} SDK vs CLI token hidden states",
            sdk_hidden_by_lang[lang],
            native_hidden,
        )
        sdk_cli_diffs.append((f"sdk_{lang}_hidden_vs_cli", hid_cli_diff))
        rel, cos, diff = _compare_arrays(
            tmp_path,
            f"sdk_{lang}_hidden",
            f"Public {lang.upper()} SDK token hidden states vs Transformers reference",
            sdk_hidden_by_lang[lang],
            ref_hidden,
            extra_checks=[
                {
                    "name": "max_sdk_vs_cli_abs_diff",
                    "label": "Maximum absolute difference vs CLI output",
                    "scope": "contract",
                    "actual": hid_cli_diff,
                    "operator": "<=",
                    "expected": 1e-6,
                    "passed": hid_cli_diff <= 1e-6,
                }
            ],
            max_relative_l2=limits["max_relative_l2"],
            min_cosine=limits["min_cosine"],
        )
        comparisons.append((f"sdk_{lang}_hidden", rel, cos, None, diff))

    rel, cos, diff = _compare_arrays(
        tmp_path,
        "pooler_output",
        "RoCBertPooler CLS output",
        native_pool,
        ref_pool,
        max_relative_l2=limits["max_relative_l2"],
        min_cosine=limits["min_cosine"],
    )
    comparisons.append(("pooler_output", rel, cos, None, diff))

    rel, cos, diff = _compare_arrays(
        tmp_path,
        "last_hidden_state",
        "RoCBertModel token hidden states",
        native_hidden,
        ref_hidden,
        max_relative_l2=limits["max_relative_l2"],
        min_cosine=limits["min_cosine"],
    )
    comparisons.append(("last_hidden_state", rel, cos, None, diff))

    if contrastive_pair is not None:
        rel, cos, diff = _compare_arrays(
            tmp_path,
            "contrastive_pooler",
            "Contrastive adversarial/clean/unrelated pooler vectors",
            contrastive_pair[0],
            contrastive_pair[1],
            extra_checks=contrastive_pair[2],
            max_relative_l2=limits["max_relative_l2"],
            min_cosine=limits["min_cosine"],
        )
        comparisons.append(("contrastive_pooler", rel, cos, None, diff))

    # Enforce all comparisons only AFTER all outputs and reference_comparison records exist.
    for slug, rel_val, cos_val, abs_lim, abs_val in comparisons:
        assert rel_val <= limits["max_relative_l2"], f"{slug} max relative L2={rel_val}"
        assert cos_val >= limits["min_cosine"], f"{slug} min cosine={cos_val}"
        if abs_lim is not None:
            assert abs_val <= abs_lim, f"{slug} max abs diff={abs_val}"
    for sdk_label, cli_diff in sdk_cli_diffs:
        assert cli_diff <= 1e-6, f"{sdk_label} max abs diff={cli_diff}"
    assert top1_agreement >= limits["min_top1_agreement"], f"top-1 agreement={top1_agreement}"
    if expected_top1 is not None:
        assert ref_top1 == list(expected_top1)
        assert native_top1 == list(expected_top1)
    if contrastive is not None:
        assert nat_margin >= 1e-4
        assert cos_drift <= limits["max_contrastive_cosine_drift"]
