# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
import subprocess
import sys

import pytest
from tokenizers import Tokenizer, decoders, models, normalizers

from families.fuyu import tokenizer as tokenizer_module
from families.fuyu.config import FuyuConfig
from families.fuyu.tests.test_e2e import _assert_semantic_answer
from families.fuyu.tokenizer import tokenizer_asset


@pytest.mark.parametrize("answer", ["stop123", "stop\nwrong answer", "a stop sign", ""])
def test_ocr_rejects_additional_or_incorrect_text(answer):
    with pytest.raises(AssertionError, match="Unexpected Fuyu answer"):
        _assert_semantic_answer("stop", answer)


def test_ocr_accepts_exact_word_or_sentence():
    _assert_semantic_answer("stop", "STOP\n")
    _assert_semantic_answer("stop", 'The word "STOP" is written on the sign.')


@pytest.mark.parametrize("markers", ["gpu or trt", "not gpu and not trt"])
def test_unknown_testcase_fails_with_comment_only_models_file(tmp_path, markers):
    model_file = tmp_path / "selection.txt"
    model_file.write_text("# no model filter\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(Path(__file__).with_name("test_e2e.py")),
         "--e2e-models-file", str(model_file), "--e2e-testcase", "unknown-testcase", "-m", markers, "-q"],
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 4, result.stdout + result.stderr
    assert "Fuyu E2E selection matched no testcase" in result.stderr


def _tokenizer_fixture(tmp_path):
    vocab = [("<unk>", 0.0), ("<s>", 0.0), ("|ENDOFTEXT|", 0.0), ("|SPEAKER|", 0.0),
             ("|NEWLINE|", 0.0), ("▁", -1.0)]
    vocab += [(f"<0x{i:02X}>", -10.0) for i in range(256)]
    tokenizer = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=True))
    tokenizer.add_special_tokens(["<unk>", "|ENDOFTEXT|"])
    tokenizer.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    tokenizer.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
         decoders.Strip(" ", 1, 0)]
    )
    path = tmp_path / "tokenizer.json"
    config = FuyuConfig(16, 20, 2, 1, len(vocab), 64, 2, 1, 2, 3, 1e-5, 25000, 4)
    payload = json.loads(tokenizer.to_str())
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, config, payload


def test_tokenizer_rejects_unknown_format_version(tmp_path):
    path, config, payload = _tokenizer_fixture(tmp_path)
    assert tokenizer_asset(path, config)[1:] == (4, 10)
    payload["version"] = "2.0"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        tokenizer_asset(path, config)


@pytest.mark.parametrize("invalid", ["fuyu-8b-bf16-colro", "unknown-testcase"])
def test_fuyu_model_with_valid_and_misspelled_case_is_rejected(invalid):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(Path(__file__).with_name("test_e2e.py")),
         "--collect-only", "--e2e-model", "fuyu", "--e2e-testcase", "fuyu-8b-bf16-ocr",
         "--e2e-testcase", invalid, "-q"],
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 4, result.stdout + result.stderr
    assert invalid in result.stderr


def test_tokenizer_limits_encoded_asset_size(tmp_path, monkeypatch):
    path, config, payload = _tokenizer_fixture(tmp_path)
    vocab = payload["model"]["vocab"]
    vocab.append(["\\" * 200, -10.0])
    config = type(config)(**{**vars(config), "vocab": len(vocab)})
    path.write_text(json.dumps(payload), encoding="utf-8")
    encoded = json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).encode()
    monkeypatch.setattr(tokenizer_module, "MAX_ASSET_BYTES", len(encoded) - 1, raising=False)
    with pytest.raises(ValueError, match="tokenizer asset"):
        tokenizer_asset(path, config)
    monkeypatch.setattr(tokenizer_module, "MAX_ASSET_BYTES", len(encoded))
    assert tokenizer_asset(path, config)[0] == encoded


def test_tokenizer_rejects_post_processor_that_repeats_prompt(tmp_path):
    from tokenizers.processors import TemplateProcessing

    path, config, _ = _tokenizer_fixture(tmp_path)
    tokenizer = Tokenizer.from_file(str(path))
    original = tokenizer.encode("▁", add_special_tokens=False).ids
    assert original
    tokenizer.post_processor = TemplateProcessing(single="$A $A", pair="$A $B")
    assert tokenizer.encode("▁", add_special_tokens=False).ids == original * 2
    tokenizer.save(str(path))
    with pytest.raises(ValueError, match="post-processor"):
        tokenizer_asset(path, config)


@pytest.mark.parametrize("case", ["fuyu-8b-bf16-ocr", "fuyu-8b-bf16-colro"])
def test_unrelated_model_selection_skips_fuyu_cases(case):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(Path(__file__).with_name("test_e2e.py")),
         "--e2e-model", "llama", "--e2e-testcase", case, "-q"],
        text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 skipped" in result.stdout
