# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest


def test_rejects_oversized_tokenizer_before_reading(tmp_path):
    from families.persimmon.tokenizer import read_tokenizer

    path = tmp_path / "tokenizer.model"
    with path.open("wb") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="size"):
        read_tokenizer(path, SimpleNamespace(vocab=262144, bos=71013, eos=71013))


def reference_prompt_ids(tokenizer, prompt, bos):
    """Apply the checkpoint's literal special-token handling to SentencePiece."""
    import re

    ids = [bos]
    specials = {"<unk>": tokenizer.unk_id(), "|ENDOFTEXT|": bos}
    for chunk in re.split(r"(<unk>|\|ENDOFTEXT\|)", prompt):
        if chunk in specials:
            ids.append(specials[chunk])
        elif chunk:
            ids.extend(tokenizer.encode(chunk))
    return ids


def tokenizer_parity(executable, tokenizer_path):
    import json
    import subprocess

    from sentencepiece import SentencePieceProcessor

    reference = SentencePieceProcessor(model_file=str(tokenizer_path))
    bos = 71013
    # The user-defined double-space piece competes with a regular space plus
    # the next word. SentencePiece 0.2.0 selects the latter path.
    assert reference.encode("Two  spaces") == [73384, 71374, 78405]
    prompts = ("", "Two  spaces", " a\tline\n", "café 東京", "🚀", "▁word", "a\x00b")
    repeated = 1000
    cases = [
        list(prompts)
        + [
            "a|ENDOFTEXT|b",
            "x<unk>y",
            "<unk>" * repeated + "a",
            "|ENDOFTEXT|" * repeated + "b",
            "<unk>|ENDOFTEXT|<unk>b",
        ]
    ]

    wanted = [[reference_prompt_ids(reference, prompt, bos) for prompt in cases[0]]]
    for offset in range(0, reference.get_piece_size(), 4096):
        ids = range(offset, min(reference.get_piece_size(), offset + 4096))
        cases.append([[token] for token in ids])
        wanted.append(["" if token in {0, bos} else reference.decode([token]) for token in ids])
    bytes_and_controls = [
        [0, bos],
        reference.encode("First line\nSecond line"),
        [reference.piece_to_id("<0xC3>"), reference.piece_to_id("<0xA9>")],
    ]
    cases.append(bytes_and_controls)
    wanted.append(
        [
            reference.decode([token for token in ids if token not in {0, bos}])
            for ids in bytes_and_controls
        ]
    )

    completed = subprocess.run(
        [str(executable), str(tokenizer_path)],
        input="".join(json.dumps(batch, ensure_ascii=False) + "\n" for batch in cases),
        capture_output=True,
        encoding="utf-8",
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    actual = completed.stdout.splitlines()
    assert len(actual) == len(wanted)
    for index, (line, expected_batch) in enumerate(zip(actual, wanted, strict=True)):
        assert json.loads(line) == expected_batch, f"Tokenizer parity failed in batch {index}"


def test_rejects_a_renamed_unknown_piece(tmp_path):
    import io

    from sentencepiece import SentencePieceTrainer, sentencepiece_model_pb2

    from families.persimmon.tokenizer import read_tokenizer

    buffer = io.BytesIO()
    SentencePieceTrainer.train(
        sentence_iterator=iter(["the capital of France is Paris", "Paris is a capital"]),
        model_writer=buffer,
        vocab_size=32,
        hard_vocab_limit=False,
        user_defined_symbols=["|ENDOFTEXT|"],
        minloglevel=2,
    )
    model = sentencepiece_model_pb2.ModelProto.FromString(buffer.getvalue())
    model.pieces[0].piece = "<unknown>"
    model.trainer_spec.unk_piece = "<unknown>"
    bos = next(index for index, piece in enumerate(model.pieces) if piece.piece == "|ENDOFTEXT|")
    path = tmp_path / "tokenizer.model"
    path.write_bytes(model.SerializeToString())

    with pytest.raises(ValueError, match="special-token"):
        read_tokenizer(path, SimpleNamespace(vocab=len(model.pieces), bos=bos, eos=bos))
