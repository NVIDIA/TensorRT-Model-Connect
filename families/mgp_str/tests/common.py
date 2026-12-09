# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared E2E selection, offline checkpoint lookup, and reference helpers for MGP-STR."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import pytest

FAMILY = "mgp_str"
TASKS = frozenset({"images_text_to_text"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"

CHECKPOINT_FILES = (
    "config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "vocab.json",
)


def _case_index() -> dict[str, tuple[Path, dict, dict]]:
    result: dict[str, tuple[Path, dict, dict]] = {}
    for path in sorted(MANIFEST_ROOT.glob("*.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        assert manifest["family"] == FAMILY
        assert manifest["task"] in TASKS
        for case in manifest["testcases"]:
            name = str(case["name"])
            assert name not in result, f"duplicate testcase name: {name}"
            result[name] = (path, manifest, case)
    return result


CASES = _case_index()


def _filters(config) -> tuple[set[str], set[str]]:
    model_filters: set[str] = set()
    for raw in config.getoption("--e2e-model") or []:
        model_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    testcase_filters: set[str] = set()
    for raw in config.getoption("--e2e-testcase") or []:
        testcase_filters.update(item.strip() for item in str(raw).split(",") if item.strip())
    return model_filters, testcase_filters


def selected_cases(config) -> tuple[list[str], bool]:
    model_filters, testcase_filters = _filters(config)
    if not model_filters and not testcase_filters:
        return sorted(CASES), False
    selected = []
    for name, (_, manifest, _) in CASES.items():
        model_match = (
            not model_filters
            or FAMILY in model_filters
            or name in model_filters
            or manifest["name"] in model_filters
        )
        if model_match and (not testcase_filters or name in testcase_filters):
            selected.append(name)
    family_selected = FAMILY in model_filters or any(
        name in model_filters or manifest["name"] in model_filters
        for name, (_, manifest, _) in CASES.items()
    )
    if family_selected and not selected:
        raise pytest.UsageError(
            f"{FAMILY} E2E is selected, but no case matches filters "
            f"(model={sorted(model_filters)}, testcase={sorted(testcase_filters)}); "
            f"available cases: {sorted(CASES)}"
        )
    return sorted(selected), True


def _testcase_only_other_family(config) -> bool:
    model_filters, testcase_filters = _filters(config)
    return not model_filters and bool(testcase_filters)


def _is_e2e_item(item) -> bool:
    func_name = str(getattr(item, "originalname", None) or item.name.split("[", 1)[0])
    return func_name.startswith("test_") and func_name.endswith("e2e")


def require_case_or_other_owner(case_name: str, request: pytest.FixtureRequest) -> None:
    model_filters, testcase_filters = _filters(request.config)
    if not testcase_filters or case_name in testcase_filters or model_filters:
        return
    collected_cases: set[str] = set()
    for item in request.session.items:
        callspec = getattr(item, "callspec", None)
        if callspec is not None and "case_name" in callspec.params and _is_e2e_item(item):
            owner_path = Path(str(item.fspath))
            if FAMILY not in owner_path.parts:
                collected_cases.add(str(callspec.params["case_name"]))
    if testcase_filters & collected_cases:
        pytest.skip(f"--e2e-testcase {sorted(testcase_filters)} belongs to another family")
    pytest.fail(
        f"--e2e-testcase {sorted(testcase_filters)} matches no E2E case collected in this session"
    )


def parametrize_cases(metafunc, fixture: str) -> None:
    names, enabled = selected_cases(metafunc.config)
    if not enabled:
        params = [
            pytest.param(
                name,
                marks=pytest.mark.skip(
                    reason="direct E2E requires --e2e-model, --e2e-models-file, or --e2e-testcase"
                ),
            )
            for name in names
        ]
    elif not names and _testcase_only_other_family(metafunc.config):
        names = sorted(CASES)
        params = names
    else:
        params = names
    metafunc.parametrize(fixture, params, ids=names)


def required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def _validate_subword_bundle_payloads(
    bpe_files: dict[str, bytes], wp_files: dict[str, bytes]
) -> None:
    from families.mgp_str import config as cfg_mod

    bpe_tokens = cfg_mod._parse_id_map(bpe_files["vocab.json"], 50257, "gpt2/vocab.json")
    if bpe_tokens[:256] != cfg_mod._gpt2_canonical_byte_tokens():
        raise ValueError("gpt2/vocab.json 0..255 does not match canonical GPT-2 byte order")
    cfg_mod.validate_bpe_tokenizer_bundle(bpe_files, bpe_tokens)

    wp_lines = tuple(wp_files["vocab.txt"].decode("utf-8").removesuffix("\n").split("\n"))
    if (
        len(wp_lines) != 30522
        or len(set(wp_lines)) != 30522
        or wp_lines[0] != "[PAD]"
        or list(wp_lines[100:104]) != ["[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    ):
        raise ValueError("bert/vocab.txt does not match BERT uncased layout")
    cfg_mod.validate_wp_tokenizer_bundle(wp_files, wp_lines)


def _verified_external_tokenizer_bytes() -> dict[str, bytes] | None:
    """Return bounded, cross-checked bytes of the 9 allowlisted external_files if staged."""
    from families.mgp_str import config as cfg_mod
    from families.mgp_str.reference.prepare import (
        BPE_TOKENIZER_FILES,
        PINNED_EXTERNAL_FILE_BYTES,
        WP_TOKENIZER_FILES,
    )

    for raw in (os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR"), "/opt/trtmc-ci"):
        if not raw:
            continue
        root = Path(raw)
        if not root.is_dir():
            continue
        if not all((root / rel).is_file() for rel in PINNED_EXTERNAL_FILE_BYTES):
            continue
        payloads: dict[str, bytes] = {}
        for rel, want_bytes in PINNED_EXTERNAL_FILE_BYTES.items():
            data = cfg_mod._read_bounded_bytes(root / rel, cfg_mod.MAX_VOCAB_FILE_BYTES, rel)
            if len(data) != want_bytes:
                raise ValueError(f"staged {rel} is {len(data)} bytes, expected {want_bytes}")
            payloads[rel] = data
        _validate_subword_bundle_payloads(
            {fn: payloads[f"gpt2/{fn}"] for fn in BPE_TOKENIZER_FILES},
            {fn: payloads[f"bert/{fn}"] for fn in WP_TOKENIZER_FILES},
        )
        return payloads
    return None


def resolve_checkpoint(manifest: dict, work_dir: Path | None = None) -> Path:
    from families.mgp_str.reference.prepare import PINNED_EXTERNAL_FILE_BYTES

    explicit_ckpt = os.environ.get(f"TRTMC_{FAMILY.upper()}_CHECKPOINT_DIR")
    if explicit_ckpt:
        checkpoint = required_path(explicit_ckpt, f"TRTMC_{FAMILY.upper()}_CHECKPOINT_DIR")
        for fn in CHECKPOINT_FILES:
            assert (checkpoint / fn).is_file(), f"missing checkpoint file {checkpoint / fn}"
    else:
        model_dir_env = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
        if model_dir_env:
            env_root = required_path(model_dir_env, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
            is_ext_only = all(
                (env_root / rel).is_file() for rel in PINNED_EXTERNAL_FILE_BYTES
            ) and not any((env_root / fn).exists() for fn in CHECKPOINT_FILES)
            if not is_ext_only:
                for fn in CHECKPOINT_FILES:
                    assert (env_root / fn).is_file(), (
                        f"TRTMC_{FAMILY.upper()}_MODEL_DIR={env_root} is missing {fn}"
                    )
                checkpoint = env_root
            else:
                checkpoint = None
        else:
            checkpoint = None

        if checkpoint is None:
            from huggingface_hub import snapshot_download

            try:
                snapshot = snapshot_download(
                    repo_id=manifest["hf_id"],
                    revision=manifest.get("hf_revision"),
                    allow_patterns=list(CHECKPOINT_FILES),
                    local_files_only=True,
                )
            except Exception as error:
                raise AssertionError(
                    f"selected {FAMILY} E2E requires cached checkpoint {manifest['hf_id']}@{manifest.get('hf_revision')}"
                ) from error
            checkpoint = Path(snapshot)

    from families.mgp_str.reference.prepare import BPE_TOKENIZER_FILES, WP_TOKENIZER_FILES

    ext_payloads = _verified_external_tokenizer_bytes()
    has_bpe_colocated = all((checkpoint / "gpt2" / fn).is_file() for fn in BPE_TOKENIZER_FILES)
    has_wp_colocated = all((checkpoint / "bert" / fn).is_file() for fn in WP_TOKENIZER_FILES)
    if (checkpoint / "gpt2").exists() and not has_bpe_colocated:
        raise FileNotFoundError(
            f"mgp_str incomplete colocated gpt2 tokenizer directory under {checkpoint}"
        )
    if (checkpoint / "bert").exists() and not has_wp_colocated:
        raise FileNotFoundError(
            f"mgp_str incomplete colocated bert tokenizer directory under {checkpoint}"
        )
    if (
        ext_payloads is not None
        and work_dir is not None
        and not (has_bpe_colocated and has_wp_colocated)
    ):
        import tempfile

        work_dir.mkdir(parents=True, exist_ok=True)
        overlay = Path(tempfile.mkdtemp(prefix="checkpoint_with_tokenizers_", dir=work_dir))
        for fn in CHECKPOINT_FILES:
            src = checkpoint / fn
            dst = overlay / fn
            if src.is_file():
                dst.symlink_to(src.resolve())
        for sub, allow, already_coloc in (
            ("gpt2", BPE_TOKENIZER_FILES, has_bpe_colocated),
            ("bert", WP_TOKENIZER_FILES, has_wp_colocated),
        ):
            for fn in allow:
                dst_file = overlay / sub / fn
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                data = (
                    (checkpoint / sub / fn).read_bytes()
                    if already_coloc
                    else ext_payloads[f"{sub}/{fn}"]
                )
                dst_file.write_bytes(data)
        return overlay
    return checkpoint


def asset_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset is missing: {path}"
    return path


def load_pinned_processor(checkpoint: Path, dependencies: list[dict]):
    """Load MgpstrProcessor strictly from the checkpoint and pinned dependency snapshots or staged external_files."""
    import shutil
    import tempfile

    from huggingface_hub import snapshot_download
    from transformers import (
        BertTokenizerFast,
        GPT2TokenizerFast,
        MgpstrProcessor,
        MgpstrTokenizer,
        ProcessorMixin,
        ViTImageProcessor,
    )

    from families.mgp_str import config as cfg_mod
    from families.mgp_str.reference.prepare import (
        BPE_TOKENIZER_FILES,
        PINNED_EXTERNAL_FILE_BYTES,
        WP_TOKENIZER_FILES,
    )

    patterns_by_repo = {
        "openai-community/gpt2": ("gpt2", list(BPE_TOKENIZER_FILES)),
        "google-bert/bert-base-uncased": ("bert", list(WP_TOKENIZER_FILES)),
    }
    ext_payloads = _verified_external_tokenizer_bytes()
    clean_tok_root = Path(tempfile.mkdtemp(prefix="mgp_str_tok_"))
    try:
        dep_dirs: dict[str, str] = {}
        for entry in dependencies:
            repo_id = entry["repo_id"]
            revision = entry["revision"]
            subdir, allow = patterns_by_repo[repo_id]
            staged_payloads: dict[str, bytes] | None = None
            if (checkpoint / subdir).exists():
                staged_payloads = {}
                for req_file in allow:
                    rel = f"{subdir}/{req_file}"
                    if not (checkpoint / rel).is_file():
                        raise FileNotFoundError(
                            f"mgp_str incomplete colocated tokenizer directory missing {rel}"
                        )
                    data = cfg_mod._read_bounded_bytes(
                        checkpoint / rel, cfg_mod.MAX_VOCAB_FILE_BYTES, rel
                    )
                    if len(data) != PINNED_EXTERNAL_FILE_BYTES[rel]:
                        raise ValueError(
                            f"colocated {rel} is {len(data)} bytes, expected {PINNED_EXTERNAL_FILE_BYTES[rel]}"
                        )
                    staged_payloads[req_file] = data
            elif ext_payloads is not None:
                staged_payloads = {
                    req_file: ext_payloads[f"{subdir}/{req_file}"] for req_file in allow
                }

            if staged_payloads is not None:
                if subdir == "gpt2":
                    bpe_tokens = cfg_mod._parse_id_map(
                        staged_payloads["vocab.json"], 50257, "gpt2/vocab.json"
                    )
                    cfg_mod.validate_bpe_tokenizer_bundle(staged_payloads, bpe_tokens)
                else:
                    wp_lines = tuple(
                        staged_payloads["vocab.txt"].decode("utf-8").removesuffix("\n").split("\n")
                    )
                    cfg_mod.validate_wp_tokenizer_bundle(staged_payloads, wp_lines)
                isolated = clean_tok_root / subdir
                isolated.mkdir(parents=True, exist_ok=True)
                for req_file, data in staged_payloads.items():
                    (isolated / req_file).write_bytes(data)
                dep_dirs[repo_id] = str(isolated)
                continue

            root = Path(
                snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    allow_patterns=allow,
                    local_files_only=True,
                )
            )
            isolated = clean_tok_root / subdir
            isolated.mkdir(parents=True, exist_ok=True)
            for req_file in allow:
                assert (root / req_file).is_file(), f"missing {repo_id}/{req_file} at {revision}"
                (isolated / req_file).write_bytes(
                    cfg_mod._read_bounded_bytes(
                        root / req_file, cfg_mod.MAX_VOCAB_FILE_BYTES, f"{subdir}/{req_file}"
                    )
                )
            dep_dirs[repo_id] = str(isolated)

        ckpt_iso = clean_tok_root / "ckpt"
        ckpt_iso.mkdir(parents=True, exist_ok=True)
        for fn in ("config.json", "preprocessor_config.json", "vocab.json"):
            (ckpt_iso / fn).write_bytes(
                cfg_mod._read_bounded_bytes(checkpoint / fn, cfg_mod.MAX_VOCAB_FILE_BYTES, fn)
            )
        image_processor = ViTImageProcessor.from_pretrained(str(ckpt_iso), local_files_only=True)
        char_tokenizer = MgpstrTokenizer.from_pretrained(str(ckpt_iso), local_files_only=True)
        bpe_tokenizer = GPT2TokenizerFast.from_pretrained(
            dep_dirs["openai-community/gpt2"], local_files_only=True
        )
        wp_tokenizer = BertTokenizerFast.from_pretrained(
            dep_dirs["google-bert/bert-base-uncased"], local_files_only=True
        )
    finally:
        shutil.rmtree(clean_tok_root, ignore_errors=True)

    processor = MgpstrProcessor.__new__(MgpstrProcessor)
    processor.char_tokenizer = char_tokenizer
    processor.bpe_tokenizer = bpe_tokenizer
    processor.wp_tokenizer = wp_tokenizer
    ProcessorMixin.__init__(processor, image_processor, char_tokenizer)
    return processor


@contextlib.contextmanager
def strict_fp32_cuda():
    """Disable TF32 during reference/parity execution and always restore global state."""
    import torch

    assert torch.cuda.is_available(), f"selected {FAMILY} test requires CUDA"
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    prev_prec = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    try:
        yield torch
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
        torch.set_float32_matmul_precision(prev_prec)
