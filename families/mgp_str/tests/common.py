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


def resolve_checkpoint(manifest: dict) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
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
    return Path(snapshot)


def asset_path(raw: str) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = TEST_ROOT / path
    assert path.is_file(), f"selected {FAMILY} E2E asset is missing: {path}"
    return path


def load_pinned_processor(checkpoint: Path, dependencies: list[dict]):
    """Load MgpstrProcessor strictly from the checkpoint and pinned dependency snapshots."""
    from huggingface_hub import snapshot_download
    from transformers import (
        AutoTokenizer,
        MgpstrProcessor,
        MgpstrTokenizer,
        ProcessorMixin,
        ViTImageProcessor,
    )

    from families.mgp_str.reference.prepare import BPE_TOKENIZER_FILES, WP_TOKENIZER_FILES

    patterns_by_repo = {
        "openai-community/gpt2": list(BPE_TOKENIZER_FILES),
        "google-bert/bert-base-uncased": list(WP_TOKENIZER_FILES),
    }
    dep_dirs: dict[str, str] = {}
    for entry in dependencies:
        repo_id = entry["repo_id"]
        revision = entry["revision"]
        allow = patterns_by_repo[repo_id]
        root = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=allow,
                local_files_only=True,
            )
        )
        for req_file in allow:
            assert (root / req_file).is_file(), f"missing {repo_id}/{req_file} at {revision}"
        dep_dirs[repo_id] = str(root)

    image_processor = ViTImageProcessor.from_pretrained(str(checkpoint), local_files_only=True)
    char_tokenizer = MgpstrTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    bpe_tokenizer = AutoTokenizer.from_pretrained(
        dep_dirs["openai-community/gpt2"], local_files_only=True
    )
    wp_tokenizer = AutoTokenizer.from_pretrained(
        dep_dirs["google-bert/bert-base-uncased"], local_files_only=True
    )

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
