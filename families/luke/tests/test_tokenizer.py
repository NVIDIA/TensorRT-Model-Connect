# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import subprocess

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers


@pytest.fixture(scope="module")
def tokenizer_binary():
    build = Path(os.environ["TRTMC_NATIVE_BUILD_DIR"])
    subprocess.run(
        ["cmake", "--build", str(build), "--parallel", "2", "--target", "test_luke_tokenizer"],
        check=True,
        timeout=600,
    )
    binary = build / "test_luke_tokenizer"
    assert binary.is_file(), "native tokenizer consumer was not built"
    return binary


@pytest.fixture
def invoke(tmp_path, tokenizer_binary):
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tokenizer = Tokenizer(
        models.BPE(vocab={token: i for i, token in enumerate(alphabet)}, merges=[])
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.add_special_tokens(["<ent>", "<ent2>"])
    source = json.loads(tokenizer.to_str())
    config = dict(
        sequence_length=8,
        max_mention_length=30,
        vocab_size=258,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        entity_markers=[256, 257],
    )

    def run(mutation=None, text="AB", subject=(0, 1), object=(1, 2)):
        if mutation:
            mutation(source)
        path = tmp_path / "tokenizer.json"
        path.write_text(json.dumps(source))
        request = dict(
            tokenizer_path=str(path), config=config, text=text, subject=subject, object=object
        )
        return subprocess.run(
            [str(tokenizer_binary)], input=json.dumps(request), text=True, capture_output=True
        )

    return run


def test_added_tokens_beyond_base_and_short_word_profile(invoke):
    process = invoke()
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert len(result["input_ids"]) == 8
    assert result["entity_position_ids"][:30] == [1, 2, 3] + [-1] * 27
    assert result["entity_position_ids"][30:] == [4, 5, 6] + [-1] * 27


def test_added_token_is_matched_inside_entity_text(invoke):
    process = invoke(text="<ent>B", subject=(0, 5), object=(5, 6))
    assert process.returncode == 0, process.stderr
    assert json.loads(process.stdout)["input_ids"][1:4] == [256, 256, 256]


@pytest.mark.parametrize("identifier", [42.5, -1, 256, 2**32 + 42, 2**64 - 1])
def test_invalid_base_vocabulary_id_is_rejected(invoke, identifier):
    process = invoke(lambda source: source["model"]["vocab"].update(A=identifier))
    assert process.returncode == 1
    assert "Invalid LUKE base vocabulary ID" in process.stderr


@pytest.mark.parametrize("field", ["id", "content"])
def test_missing_added_token_field_is_rejected(invoke, field):
    process = invoke(lambda source: source["added_tokens"][0].pop(field))
    assert process.returncode == 1
    assert field in process.stderr


@pytest.mark.parametrize("identifier", [-1, 2147483648, 18446744073709551615, 1.5])
def test_invalid_added_token_id_is_rejected(invoke, identifier):
    process = invoke(lambda source: source["added_tokens"][0].update(id=identifier))
    assert process.returncode == 1
    assert "nonnegative" in process.stderr


def test_sparse_unused_added_id_does_not_expand_vocabulary(invoke):
    process = invoke(
        lambda source: source["added_tokens"].append(
            dict(id=2000000000, content="<unused>", special=False)
        )
    )
    assert process.returncode == 0, process.stderr


def test_empty_token_entity_is_rejected(invoke):
    process = invoke(text=" A", subject=(0, 1), object=(1, 2))
    assert process.returncode == 1
    assert "at least one token" in process.stderr
