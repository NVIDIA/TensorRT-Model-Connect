# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Direct build, native CLI + C/C++ SDK, and independent PeptideCLM reference E2E for RoFormer."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from tools.e2e_evidence import record_evidence
from tools.variant_coverage import covers_variant

from families.roformer import checkpoint as ckpt_mod
from families.roformer.model import vocabulary_id_for_bytes

FAMILY = "roformer"
TASK = "masked_text_to_token_scores"
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
EXTERNAL_FILES_ENV = "TRTMC_ROFORMER_MODEL_DIR"
CHECKPOINT_OVERRIDE_ENV = "TRTMC_ROFORMER_CHECKPOINT_DIR"

# Precision bounds against the FP32 Transformers RoFormerForMaskedLM reference
# (verified across all 4 manifest cases in test_e2e.py and synthetic architectural
# break controls in test_precision_gpu.py).
_MAX_ABS_TOLERANCE = {
    "fp32": 5.0e-4,
    "fp16": 2.5e-2,
    "bf16": 2.0e-1,
}
_MIN_COSINE = {
    "fp32": 0.999999,
    "fp16": 0.99995,
    "bf16": 0.9995,
}
# FP8 (fp32 graph, FP8 encoder projections) against the same FP32 reference: measured at most
# 1.04 and at least 0.99974 on the two manifest prompts (B200, B300); activation scales x0.3
# give 2.0 to 3.7 and 0.9968 to 0.9993, x0.1 also flips the top token (see the README).
_MAX_ABS_TOLERANCE["fp8"] = 1.5
_MIN_COSINE["fp8"] = 0.9995


def _variant(manifest: dict) -> str:
    """Threshold key of a manifest: its quantization when quantized, else its precision."""
    quantization = manifest.get("quantization")
    return manifest["precision"] if quantization in (None, "none") else quantization


def _load_cases() -> tuple[dict[str, dict], dict[str, tuple[dict, dict]]]:
    manifests: dict[str, dict] = {}
    cases: dict[str, tuple[dict, dict]] = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] == TASK
        assert manifest["tensor_parallel_size"] == 1
        assert manifest["name"] not in manifests
        manifests[manifest["name"]] = manifest
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in cases, f"duplicate RoFormer testcase: {name}"
            cases[name] = (manifest, case)
    assert cases
    return manifests, cases


MANIFESTS, CASES = _load_cases()


def _parse_selector_list(items) -> set[str]:
    return {entry.strip() for raw in (items or []) for entry in str(raw).split(",") if entry.strip()}


def _parsed_model_selectors(config) -> set[str]:
    models = _parse_selector_list(config.getoption("--e2e-model"))
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        models |= _parse_selector_list(
            line
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith("#")
        )
    return models


def _resolve_selection(config) -> tuple[list[str], str]:
    models = _parsed_model_selectors(config)
    cases = _parse_selector_list(config.getoption("--e2e-testcase"))

    if not models and not cases:
        return sorted(CASES), "unselected"

    owned_identifiers = {FAMILY, *MANIFESTS, *CASES}
    matched = [
        name
        for name, (manifest, _) in CASES.items()
        if (not models or bool(models & {FAMILY, manifest["name"], name}))
        and (not cases or name in cases)
    ]
    if (models & owned_identifiers) and not matched:
        raise pytest.UsageError(
            f"RoFormer E2E selector matched no cases (models={sorted(models)}, cases={sorted(cases)})"
        )
    if not matched:
        return [], "other_family"
    return sorted(matched), "selected"


def pytest_generate_tests(metafunc) -> None:
    if "case_name" not in metafunc.fixturenames:
        return
    names, mode = _resolve_selection(metafunc.config)
    if mode == "unselected":
        params = [
            pytest.param(name, marks=pytest.mark.skip(reason="Explicit E2E selector required"))
            for name in names
        ]
    elif mode == "other_family":
        params = [None]
    else:
        params = names
    metafunc.parametrize("case_name", params)


def _validate_testcase_selection(case_name: str | None, request) -> None:
    testcase_filters = _parse_selector_list(request.config.getoption("--e2e-testcase"))
    model_filters = _parsed_model_selectors(request.config)
    if testcase_filters and not model_filters:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if hasattr(item, "callspec") and (item.originalname or "").endswith("e2e")
        }
        collected.discard(None)
        if missing := testcase_filters - collected:
            pytest.fail(f"E2E selectors matched no collected cases: {sorted(missing)}")
    if case_name is None:
        pytest.skip("Selection belongs to another collected family")


def _required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _resolve_checkpoint_snapshot(manifest: dict) -> Path:
    override = os.environ.get(CHECKPOINT_OVERRIDE_ENV)
    if override:
        directory = _required_path(override, CHECKPOINT_OVERRIDE_ENV)
        assert (directory / "config.json").is_file(), f"{CHECKPOINT_OVERRIDE_ENV} has no config.json"
        return directory

    # Allow TRTMC_ROFORMER_MODEL_DIR to carry a full prepared checkpoint directory if a caller set it so;
    # in CI, TRTMC_ROFORMER_MODEL_DIR holds only staged external_files without config.json.
    model_env = os.environ.get(EXTERNAL_FILES_ENV)
    if model_env and (Path(model_env) / "config.json").is_file():
        return Path(model_env)

    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=manifest["hf_id"],
            revision=manifest["hf_revision"],
            local_files_only=True,
        )
    except Exception as error:  # noqa: BLE001
        raise AssertionError(
            f"selected {FAMILY} E2E requires cached checkpoint "
            f"{manifest['hf_id']}@{manifest['hf_revision']}: {error}"
        ) from error
    return Path(snapshot)


def _find_external_tokenizer_files(manifest: dict, checkpoint: Path) -> dict[str, Path]:
    rels = [item["path"] for item in manifest["external_files"]]
    roots = [
        checkpoint,
        Path(os.environ[EXTERNAL_FILES_ENV]) if os.environ.get(EXTERNAL_FILES_ENV) else None,
    ]
    for root in roots:
        if root is None:
            continue
        nested = [root / rel for rel in rels]
        if all(p.is_file() for p in nested):
            return {rel: p.resolve() for rel, p in zip(rels, nested, strict=True)}
        if any(p.exists() for p in nested):
            continue
        flat = [root / Path(rel).name for rel in rels]
        if all(p.is_file() for p in flat):
            return {rel: p.resolve() for rel, p in zip(rels, flat, strict=True)}
    raise FileNotFoundError(
        f"staged RoFormer external tokenizer pair {rels!r} was not found as a complete pair in "
        f"checkpoint or {EXTERNAL_FILES_ENV}"
    )


def _stage_model_dir(manifest: dict, tmp_dir: Path) -> tuple[Path, Path, Path]:
    checkpoint = _resolve_checkpoint_snapshot(manifest)
    ext_files = _find_external_tokenizer_files(manifest, checkpoint)
    if all((checkpoint / rel).is_file() for rel in ext_files):
        staged = checkpoint
    else:
        staged = tmp_dir / "staged_checkpoint"
        staged.mkdir(parents=True, exist_ok=True)
        for entry in checkpoint.iterdir():
            if entry.name == "tokenizer":
                continue
            dest = staged / entry.name
            if not dest.exists() and not dest.is_symlink():
                dest.symlink_to(entry.resolve())
        for rel, target in ext_files.items():
            dest = staged / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() and not dest.is_symlink():
                dest.symlink_to(target)
    return (
        staged,
        staged / "tokenizer" / "new_vocab.txt",
        staged / "tokenizer" / "new_splits.txt",
    )


def _runtime_binaries() -> tuple[Path, Path, Path, Path]:
    binary = _required_path(os.environ.get("TRTMC_BINARY"), "TRTMC_BINARY")
    runtime_root = _required_path(os.environ.get("TRTMC_RUNTIME_ROOT"), "TRTMC_RUNTIME_ROOT")
    native_build = _required_path(os.environ.get("TRTMC_NATIVE_BUILD_DIR"), "TRTMC_NATIVE_BUILD_DIR")
    assert (runtime_root / "libtrtmc_backend_trt.so").is_file()
    assert (runtime_root / f"libtrtmc_model_{FAMILY}.so").is_file()
    sdk_c = native_build / f"test_{FAMILY}_sdk_c"
    sdk_cpp = native_build / f"test_{FAMILY}_sdk_cpp"
    if not sdk_c.is_file() or not sdk_cpp.is_file():
        subprocess.run(
            [
                "cmake",
                "--build",
                str(native_build),
                "--parallel",
                "4",
                "--target",
                f"test_{FAMILY}_sdk_c",
                f"test_{FAMILY}_sdk_cpp",
            ],
            check=True,
            timeout=180,
        )
    assert sdk_c.is_file(), f"missing built C SDK consumer: {sdk_c}"
    assert sdk_cpp.is_file(), f"missing built C++ SDK consumer: {sdk_cpp}"
    return binary, runtime_root, sdk_c, sdk_cpp


def _run_json(cmd: list[str], runtime_root: Path) -> dict:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (str(runtime_root), env.get("LD_LIBRARY_PATH", "")) if value
    )
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True, env=env, timeout=180)
    for line in reversed(completed.stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            return json.loads(stripped)
    raise AssertionError(f"command produced no JSON payload: {cmd}\nstdout={completed.stdout}")


@pytest.fixture(scope="module")
def built_manifests(tmp_path_factory):
    import torch
    from transformers import RoFormerConfig, RoFormerForMaskedLM

    from .reference_tokenizer import SMILES_SPE_Tokenizer

    assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, (
        f"selected {FAMILY} E2E requires a CUDA GPU"
    )
    cache: dict[str, tuple[Path, object, object, str]] = {}
    ref_holder: dict[Path, tuple[object, object, str]] = {}

    def get(manifest: dict):
        name = manifest["name"]
        if name not in cache:
            work = tmp_path_factory.mktemp(f"roformer-{name}")
            staged, vocab_file, splits_file = _stage_model_dir(manifest, work)
            bundle = work / manifest["bundle"]
            # Run family build first so config, tokenizer, and archive metadata are validated
            # before constructing the reference model from the validated weights.
            build(
                BuildRequest(
                    model_dir=staged,
                    output_path=bundle,
                    family=FAMILY,
                    task=manifest["task"],
                    precision=manifest["precision"],
                    max_sequence_length=manifest["max_sequence_length"],
                    tensor_parallel_size=manifest["tensor_parallel_size"],
                    quantization=manifest.get("quantization"),
                )
            )
            ckpt_key = staged.resolve()
            if ckpt_key not in ref_holder:
                ref_tok = SMILES_SPE_Tokenizer(vocab_file, splits_file)
                validated_cfg = ckpt_mod.load_config(staged)
                tok_assets = ckpt_mod.load_tokenizer_assets(staged, validated_cfg)
                expected_vocab_id = vocabulary_id_for_bytes(tok_assets.vocab_bytes)
                validated_state = ckpt_mod._open_torch_checkpoint(staged, validated_cfg)
                hf_cfg = RoFormerConfig(
                    vocab_size=validated_cfg.vocab_size,
                    embedding_size=validated_cfg.embedding_size,
                    hidden_size=validated_cfg.hidden_size,
                    num_hidden_layers=validated_cfg.num_hidden_layers,
                    num_attention_heads=validated_cfg.num_attention_heads,
                    intermediate_size=validated_cfg.intermediate_size,
                    hidden_act="gelu",
                    hidden_dropout_prob=0.0,
                    attention_probs_dropout_prob=0.0,
                    max_position_embeddings=validated_cfg.max_position_embeddings,
                    type_vocab_size=validated_cfg.type_vocab_size,
                    layer_norm_eps=validated_cfg.layer_norm_eps,
                    pad_token_id=validated_cfg.pad_token_id,
                    rotary_value=validated_cfg.rotary_value,
                    tie_word_embeddings=validated_cfg.tie_word_embeddings,
                    attn_implementation="eager",
                )
                ref_model = RoFormerForMaskedLM.from_pretrained(
                    None, config=hf_cfg, state_dict=validated_state, dtype=torch.float32
                ).eval()
                ref_holder[ckpt_key] = (ref_tok, ref_model, expected_vocab_id)
            ref_tok, ref_model, expected_vocab_id = ref_holder[ckpt_key]
            cache[name] = (bundle, ref_tok, ref_model, expected_vocab_id)
        return cache[name]

    return get


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp32")
@covers_variant(precision="fp16")
@covers_variant(precision="bf16")
@covers_variant(precision="fp32", quantization="fp8")
def test_e2e(case_name: str | None, request, tmp_path: Path) -> None:
    _validate_testcase_selection(case_name, request)
    assert case_name is not None
    import torch
    manifest, case = CASES[case_name]
    precision = _variant(manifest)
    binary, runtime_root, sdk_c, sdk_cpp = _runtime_binaries()
    bundle, ref_tok, ref_model, expected_vocab_id = request.getfixturevalue("built_manifests")(
        manifest
    )

    # Write the exact prompt file and read it back so every consumer and recorded evidence share the same file.
    prompt_file = tmp_path / "prompt.smiles.txt"
    prompt_file.write_text(case["prompt"], encoding="utf-8")
    prompt_text = prompt_file.read_text(encoding="utf-8")

    encoded = ref_tok(
        prompt_text,
        padding="max_length",
        truncation=False,
        max_length=manifest["max_sequence_length"],
    )
    unpadded_ids = ref_tok(prompt_text)["input_ids"]
    mask_positions = [
        idx for idx, token_id in enumerate(unpadded_ids) if token_id == ref_tok.mask_token_id
    ]
    assert mask_positions, f"{case_name} prompt must contain at least one [MASK]"

    # 1. Native CLI with UTF-8 --text (exercises C++ SmilesSpeTokenizer + framing + TensorRT engine)
    cli_text_payload = _run_json(
        [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--task",
            TASK,
            "--text",
            prompt_text,
        ],
        runtime_root,
    )

    # 2. Native CLI with --token-ids, C SDK, and C++ SDK must agree within 1e-6 (JSON formatting) with CLI --text
    token_ids_file = tmp_path / "token_ids.json"
    token_ids_file.write_text(json.dumps(unpadded_ids), encoding="utf-8")
    cli_ids_payload = _run_json(
        [
            str(binary),
            "encode",
            str(bundle),
            "--runtime-root",
            str(runtime_root),
            "--task",
            TASK,
            "--token-ids",
            token_ids_file.read_text(encoding="utf-8"),
        ],
        runtime_root,
    )
    c_payload = _run_json([str(sdk_c), str(bundle), str(runtime_root), prompt_text], runtime_root)
    cpp_payload = _run_json(
        [str(sdk_cpp), str(bundle), str(runtime_root), prompt_text], runtime_root
    )

    expected_shape = [len(mask_positions), ref_model.config.vocab_size]
    expected_positions = [
        {"token_id": ref_tok.mask_token_id, "token_index": pos, "input_index": 0}
        for pos in mask_positions
    ]
    assert cli_text_payload["axes"] == ["selected_position", "vocabulary_id"]
    assert cli_ids_payload["axes"] == ["selected_position", "vocabulary_id"]
    for label, payload in (
        ("cli_text", cli_text_payload),
        ("cli_ids", cli_ids_payload),
        ("sdk_c", c_payload),
        ("sdk_cpp", cpp_payload),
    ):
        assert payload["shape"] == expected_shape, f"{label} shape mismatch"
        assert payload["vocabulary_id"] == expected_vocab_id, f"{label} vocabulary_id mismatch"
        slim_positions = [
            {
                "token_id": row["token_id"],
                "token_index": row["token_index"],
                "input_index": row["input_index"],
            }
            for row in payload["positions"]
        ]
        assert slim_positions == expected_positions, f"{label} positions mismatch"
        assert len(payload["logits"]) == expected_shape[0] * expected_shape[1], (
            f"{label} flat logits length mismatch"
        )

    native_logits = np.asarray(cli_text_payload["logits"], dtype=np.float32).reshape(expected_shape)
    ids_logits = np.asarray(cli_ids_payload["logits"], dtype=np.float32).reshape(expected_shape)
    c_logits = np.asarray(c_payload["logits"], dtype=np.float32).reshape(expected_shape)
    cpp_logits = np.asarray(cpp_payload["logits"], dtype=np.float32).reshape(expected_shape)
    assert native_logits.shape == ids_logits.shape == c_logits.shape == cpp_logits.shape
    assert np.allclose(native_logits, ids_logits, rtol=0.0, atol=1e-6)
    assert np.allclose(native_logits, c_logits, rtol=0.0, atol=1e-6)
    assert np.allclose(native_logits, cpp_logits, rtol=0.0, atol=1e-6)

    with torch.inference_mode():
        ref_input_ids = torch.tensor([encoded["input_ids"]], dtype=torch.long)
        ref_attention = (ref_input_ids != int(ref_tok.pad_token_id)).long()
        reference_logits = (
            ref_model(input_ids=ref_input_ids, attention_mask=ref_attention)
            .logits[0, mask_positions]
            .float()
            .numpy()
        )

    assert native_logits.shape == reference_logits.shape
    assert np.isfinite(native_logits).all() and np.isfinite(reference_logits).all()

    native_top_ids = [int(row.argmax()) for row in native_logits]
    reference_top_ids = [int(row.argmax()) for row in reference_logits]
    native_top_tokens = ref_tok.convert_ids_to_tokens(native_top_ids)
    reference_top_tokens = ref_tok.convert_ids_to_tokens(reference_top_ids)

    max_abs_err = float(np.max(np.abs(native_logits - reference_logits)))
    denom = float(np.linalg.norm(native_logits) * np.linalg.norm(reference_logits))
    cosine = float(np.sum(native_logits * reference_logits) / denom) if denom > 0.0 else 0.0
    max_tol = _MAX_ABS_TOLERANCE[precision]
    min_cos = _MIN_COSINE[precision]

    native_npy = tmp_path / "native_logits.npy"
    reference_npy = tmp_path / "reference_logits.npy"
    np.save(native_npy, native_logits)
    np.save(reference_npy, reference_logits)

    record_evidence(
        "inputs",
        {
            "prompt": prompt_text,
            "prompt_file": prompt_file,
            "token_ids": unpadded_ids,
            "mask_positions": mask_positions,
        },
    )
    record_evidence(
        "native",
        {
            "text": " | ".join(native_top_tokens),
            "token_ids": native_top_ids,
            "logits": native_npy,
        },
    )
    record_evidence(
        "reference",
        {
            "reference_text": " | ".join(reference_top_tokens),
            "reference_ids": reference_top_ids,
            "logits": reference_npy,
        },
    )
    expected_motifs = list(case["expected_top_tokens"])
    matching_masks = sum(
        a == b for a, b in zip(native_top_tokens, reference_top_tokens, strict=True)
    )
    expected_motif_matches = sum(
        a == e and r == e
        for a, r, e in zip(native_top_tokens, reference_top_tokens, expected_motifs, strict=True)
    )
    record_evidence(
        "reference_comparison",
        {
            "label": f"{precision.upper()} masked-token logits vs Transformers FP32 reference",
            "scope": "independent_reference",
            "enforced": True,
            "native": native_npy,
            "reference": reference_npy,
            "checks": [
                {
                    "name": "max_absolute_error",
                    "label": "Maximum absolute logit error",
                    "scope": "independent_reference",
                    "actual": max_abs_err,
                    "operator": "<=",
                    "expected": max_tol,
                    "passed": max_abs_err <= max_tol,
                },
                {
                    "name": "cosine",
                    "label": "Cosine similarity",
                    "scope": "independent_reference",
                    "actual": cosine,
                    "operator": ">=",
                    "expected": min_cos,
                    "passed": cosine >= min_cos,
                },
                {
                    "name": "top_token_agreement",
                    "label": "Masked positions with identical top SMILES token",
                    "scope": "independent_reference",
                    "actual": matching_masks,
                    "operator": "==",
                    "expected": len(mask_positions),
                    "passed": native_top_tokens == reference_top_tokens,
                },
                {
                    "name": "expected_motif_agreement",
                    "label": "Masked positions matching expected peptide motif",
                    "scope": "independent_reference",
                    "actual": expected_motif_matches,
                    "operator": "==",
                    "expected": len(expected_motifs),
                    "passed": native_top_tokens == expected_motifs
                    and reference_top_tokens == expected_motifs,
                },
            ],
        },
    )

    assert max_abs_err <= max_tol, (
        f"{case_name} ({precision}): max_abs_err={max_abs_err:.6g} > {max_tol}"
    )
    assert cosine >= min_cos, f"{case_name} ({precision}): cosine={cosine:.8f} < {min_cos}"
    assert native_top_ids == reference_top_ids
    assert native_top_tokens == case["expected_top_tokens"]
