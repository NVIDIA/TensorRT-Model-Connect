# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from . import reference_nltk


@pytest.fixture
def corpus(tmp_path):
    source = tmp_path / "model" / "snapshots" / "revision" / "blocklist" / "nltk_data"
    punkt = source / "tokenizers" / "punkt_tab.zip"
    punkt.parent.mkdir(parents=True)
    with ZipFile(punkt, "w") as archive:
        archive.writestr("punkt_tab/english/", b"")
        for filename in (
            "abbrev_types.txt",
            "collocations.tab",
            "ortho_context.tab",
            "sent_starters.txt",
        ):
            archive.writestr(f"punkt_tab/english/{filename}", b"")
    wordnet = source / "corpora" / "wordnet.zip"
    wordnet.parent.mkdir()
    with ZipFile(wordnet, "w") as archive:
        archive.writestr("wordnet/index.noun", "robot n 1 0 1 0 00000001\n")
    for archive_path in (punkt, wordnet):
        archive_path.chmod(0o644)
    source.chmod(0o775)
    return source


def test_nltk_reads_private_corpus_from_group_writable_flat_snapshot(corpus, monkeypatch):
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


def test_corpus_link_outside_snapshot_cache_is_rejected(corpus, tmp_path):
    source_file = corpus / "tokenizers/punkt_tab.zip"
    outside = tmp_path / "outside.txt"
    outside.write_bytes(source_file.read_bytes())
    source_file.unlink()
    source_file.symlink_to(outside)

    with pytest.raises(ValueError, match="escapes the guardrail snapshot"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("An out-of-cache corpus file became available")


def _protect_cache_directories(root):
    for path in root.rglob("*"):
        if path.is_dir():
            path.chmod(0o755)


def _link_corpus_blob(corpus, tmp_path, deduplicated):
    source_file = corpus / "tokenizers/punkt_tab.zip"
    contents = b"approx\n"
    assert source_file.read_bytes() != contents
    model_blob = tmp_path / "model" / "blobs" / "punkt"
    model_blob.parent.mkdir()
    if deduplicated:
        shared_blob = tmp_path / "blobs" / "shard" / "punkt"
        shared_blob.parent.mkdir(parents=True)
        shared_blob.write_bytes(contents)
        shared_blob.chmod(0o644)
        model_blob.symlink_to(shared_blob)
    else:
        model_blob.write_bytes(contents)
        model_blob.chmod(0o644)
    source_file.unlink()
    source_file.symlink_to(model_blob)
    _protect_cache_directories(tmp_path)
    return source_file, contents


@pytest.mark.parametrize("deduplicated", [False, True])
def test_hub_blob_links_are_staged_as_private_files(corpus, tmp_path, deduplicated):
    source_file, contents = _link_corpus_blob(corpus, tmp_path, deduplicated)

    with reference_nltk.private_corpus(corpus) as staged:
        copy = staged / source_file.relative_to(corpus)
        assert copy.read_bytes() == contents
        assert not copy.is_symlink()
        assert copy.stat().st_nlink == 1


@pytest.mark.parametrize(
    ("deduplicated", "directory"), [(False, "model/blobs"), (True, "blobs/shard")]
)
def test_group_writable_blob_directory_is_rejected(corpus, tmp_path, deduplicated, directory):
    _link_corpus_blob(corpus, tmp_path, deduplicated)
    (tmp_path / directory).chmod(0o775)

    with pytest.raises(ValueError, match="escapes the guardrail snapshot"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("A group-writable blob directory became trusted")


def test_nonregular_corpus_entry_is_rejected(corpus):
    source_file = corpus / "tokenizers/punkt_tab.zip"
    source_file.unlink()
    os.mkfifo(source_file)

    with pytest.raises(ValueError, match="not a regular file"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("A FIFO became available as corpus data")


def test_oversized_corpus_entry_is_rejected(corpus):
    source_file = corpus / "tokenizers/punkt_tab.zip"
    with source_file.open("wb") as file:
        file.truncate(reference_nltk._MAX_CORPUS_FILE_BYTES + 1)

    with pytest.raises(ValueError, match="too large"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("An oversized corpus file became available")


@pytest.mark.parametrize("destination", ["outside.txt", "unrelated-model/blobs/punkt"])
def test_model_blob_link_cannot_escape_to_unrelated_files(corpus, tmp_path, destination):
    source_file = corpus / "tokenizers/punkt_tab.zip"
    outside = tmp_path / destination
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_bytes(b"unexpected\n")
    link = tmp_path / "model" / "blobs" / "punkt"
    link.parent.mkdir()
    link.symlink_to(outside)
    source_file.unlink()
    source_file.symlink_to(link)
    _protect_cache_directories(tmp_path)

    with pytest.raises(ValueError, match="escapes the guardrail snapshot"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("An unrelated file became available as corpus data")


@pytest.mark.parametrize("mode", [0o664, 0o666])
def test_archive_writable_by_other_accounts_is_rejected(corpus, mode):
    wordnet = corpus / "corpora/wordnet.zip"
    wordnet.chmod(mode)

    with pytest.raises(ValueError, match="Corpus archive is writable by other accounts"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("A writable archive became trusted corpus data")


def test_shared_snapshot_cannot_redirect_to_a_different_owned_blob(corpus, tmp_path):
    source_file = corpus / "tokenizers/punkt_tab.zip"
    model_blob = tmp_path / "model" / "blobs" / "unrelated"
    model_blob.parent.mkdir()
    model_blob.write_bytes(b"unexpected\n")
    model_blob.chmod(0o444)
    source_file.unlink()
    source_file.symlink_to(model_blob)

    with pytest.raises(ValueError, match="escapes the guardrail snapshot"):
        with reference_nltk.private_corpus(corpus):
            pytest.fail("A shared directory redirected the corpus to another blob")


def test_cache_root_alias_does_not_change_snapshot_identity(corpus, tmp_path):
    alias = tmp_path / "cache-alias"
    alias.symlink_to(tmp_path / "model", target_is_directory=True)
    aliased_corpus = alias / corpus.relative_to(tmp_path / "model")

    with reference_nltk.private_corpus(aliased_corpus) as staged:
        relative = "tokenizers/punkt_tab.zip"
        assert (staged / relative).read_bytes() == (corpus / relative).read_bytes()


def test_flat_archive_open_keeps_original_directory_when_entry_is_replaced(
    corpus, tmp_path, monkeypatch
):
    tokenizers = corpus / "tokenizers"
    original = (tokenizers / "punkt_tab.zip").read_bytes()
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    replacement_file = replacement / "punkt_tab.zip"
    replacement_file.write_bytes(b"unexpected")
    replacement_file.chmod(0o444)
    original_open = os.open
    replaced = False

    def open_during_rename(path, *args, **kwargs):
        nonlocal replaced
        if not replaced and str(path).endswith("punkt_tab.zip"):
            replaced = True
            tokenizers.rename(corpus / "old-tokenizers")
            tokenizers.symlink_to(replacement, target_is_directory=True)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(reference_nltk.os, "open", open_during_rename)
    with reference_nltk.private_corpus(corpus) as staged:
        assert replaced
        assert (staged / "tokenizers/punkt_tab.zip").read_bytes() == original
