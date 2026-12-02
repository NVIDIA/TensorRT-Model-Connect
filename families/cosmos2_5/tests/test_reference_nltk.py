# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from . import reference_nltk


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    source = tmp_path / "snapshot" / "blocklist" / "nltk_data"
    punkt = source / "tokenizers" / "punkt_tab" / "english"
    punkt.mkdir(parents=True)
    for filename in (
        "abbrev_types.txt",
        "collocations.tab",
        "ortho_context.tab",
        "sent_starters.txt",
    ):
        (punkt / filename).write_bytes(b"")
    wordnet = source / "corpora" / "wordnet.zip"
    wordnet.parent.mkdir()
    with ZipFile(wordnet, "w") as archive:
        archive.writestr("wordnet/index.noun", "robot n 1 0 1 0 00000001\n")
    paths = [*punkt.iterdir(), wordnet]
    monkeypatch.setattr(
        reference_nltk,
        "_CORPUS_SHA256",
        {
            path.relative_to(source).as_posix(): sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
    )
    source.chmod(0o775)
    return source


def test_nltk_reads_private_corpus_from_group_writable_snapshot(corpus, monkeypatch):
    nltk = pytest.importorskip("nltk", minversion="3.10.4")
    original_paths = [str(corpus)]
    monkeypatch.setattr(nltk.data, "path", original_paths)

    def original_materialize(path):
        return path

    checker = SimpleNamespace(_materialize_nltk_data=original_materialize)
    resource = "tokenizers/punkt_tab/english/"
    with pytest.warns(RuntimeWarning, match="writable"):
        with pytest.raises(LookupError, match="Refused, writable by other accounts"):
            nltk.data.find(resource)

    with reference_nltk.guardrail_corpus(checker, corpus, monkeypatch):
        staged = checker._materialize_nltk_data(corpus)
        nltk.data.path.append(str(staged))
        assert nltk.tokenize.PunktTokenizer().tokenize("Robots move. Then they stop.") == [
            "Robots move.",
            "Then they stop.",
        ]
        with nltk.data.find("corpora/wordnet.zip/wordnet/index.noun").open() as words:
            assert words.read().startswith(b"robot")
        assert staged.stat().st_mode & 0o077 == 0
        assert not any(path.is_symlink() for path in staged.rglob("*"))
    assert not staged.exists()
    assert nltk.data.path is original_paths
    assert checker._materialize_nltk_data is original_materialize
    assert corpus.stat().st_mode & 0o020


def test_changed_corpus_is_rejected(corpus):
    changed = corpus / "tokenizers/punkt_tab/english/abbrev_types.txt"
    changed.write_bytes(b"unexpected")

    with pytest.raises(ValueError, match="Corpus checksum mismatch"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("Unverified corpus became available")
