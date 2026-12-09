# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Case selection, checkpoint and runtime lookup, and the official reference for Nougat tests."""

from __future__ import annotations

import json
import os
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

FAMILY = "nougat"
TASKS = frozenset({"images_text_to_text"})
TEST_ROOT = Path(__file__).resolve().parent
MANIFEST_ROOT = TEST_ROOT / "manifests"
# The files the family and the reference read; the repository also carries a
# duplicate pytorch_model.bin that neither needs.
CHECKPOINT_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
)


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


def _filters(config, option: str) -> set[str]:
    values = set()
    for raw in config.getoption(option) or []:
        values.update(item.strip() for item in str(raw).split(",") if item.strip())
    return values


def _model_filters(config) -> set[str]:
    model_filters = _filters(config, "--e2e-model")
    models_file = config.getoption("--e2e-models-file")
    if models_file:
        model_filters.update(
            line.strip()
            for line in Path(models_file).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    return model_filters


def selected_cases(config) -> tuple[list[str], bool]:
    """The cases the E2E selectors name, and whether any selector was given."""
    model_filters = _model_filters(config)
    testcase_filters = _filters(config, "--e2e-testcase")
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
    return sorted(selected), True


def parametrize_cases(metafunc, fixture: str) -> None:
    names, enabled = selected_cases(metafunc.config)
    model_filters = _model_filters(metafunc.config)
    owned = {FAMILY, *CASES, *(manifest["name"] for _, manifest, _ in CASES.values())}
    if not names and owned & model_filters:
        raise pytest.UsageError(f"no {FAMILY} testcase matches the supplied selectors")
    if model_filters and not owned & model_filters:
        parameters = []
    elif not enabled:
        parameters = [
            pytest.param(
                name, marks=pytest.mark.skip(reason="direct E2E requires explicit selection")
            )
            for name in names
        ]
    else:
        # A testcase-only selection is resolved against all collected families.
        parameters = names or [None]
    metafunc.parametrize(fixture, parameters)


def require_selected_case(request, case_name: str | None) -> None:
    requested = _filters(request.config, "--e2e-testcase")
    if requested:
        collected = {
            item.callspec.params.get("case_name")
            for item in request.session.items
            if getattr(item, "callspec", None)
            and fnmatchcase(getattr(item, "originalname", "") or "", "test_*e2e")
        }
        if missing := requested - collected:
            pytest.fail(f"unrecognized E2E testcases: {', '.join(sorted(missing))}")
    if case_name is None:
        pytest.skip("testcase selection belongs to another family")


def required_path(value: str | None, label: str) -> Path:
    assert value, f"selected {FAMILY} E2E requires {label}"
    path = Path(value)
    assert path.exists(), f"selected {FAMILY} E2E {label} does not exist: {path}"
    return path


def model_dir(hf_id: str, revision: str | None) -> Path:
    explicit = os.environ.get(f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    if explicit:
        return required_path(explicit, f"TRTMC_{FAMILY.upper()}_MODEL_DIR")
    from huggingface_hub import snapshot_download

    try:
        snapshot = snapshot_download(
            repo_id=hf_id,
            revision=revision,
            allow_patterns=list(CHECKPOINT_FILES),
            local_files_only=True,
        )
    except Exception as error:
        raise AssertionError(
            f"selected {FAMILY} E2E requires the exact cached checkpoint {hf_id}"
        ) from error
    return Path(snapshot)


class Reference:
    """Pinned Transformers FP32 greedy decoding with the original Nougat processor."""

    def __init__(self, checkpoint: Path, *, device: str) -> None:
        import torch
        from transformers import AutoTokenizer, NougatImageProcessor, VisionEncoderDecoderModel

        self.device = device
        self.torch = torch
        self.processor = NougatImageProcessor.from_pretrained(
            str(checkpoint), local_files_only=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
        self.model = (
            VisionEncoderDecoderModel.from_pretrained(
                str(checkpoint),
                dtype=torch.float32,
                attn_implementation="eager",
                local_files_only=True,
            )
            .to(device)
            .eval()
        )

    def pixel_values(self, image_path: Path):
        from PIL import Image

        with Image.open(image_path) as image:
            return self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values

    def generate(self, image_path: Path, count: int) -> list[int]:
        torch = self.torch
        previous_precision = torch.get_float32_matmul_precision()
        previous_cudnn = torch.backends.cudnn.allow_tf32
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.inference_mode():
                tokens = self.model.generate(
                    self.pixel_values(image_path).to(self.device),
                    decoder_start_token_id=0,
                    max_new_tokens=count,
                    bad_words_ids=[[self.tokenizer.unk_token_id]],
                    do_sample=False,
                    num_beams=1,
                )[0].tolist()
        finally:
            torch.set_float32_matmul_precision(previous_precision)
            torch.backends.cudnn.allow_tf32 = previous_cudnn
        assert tokens[0] == 0
        return tokens[1:]

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)
