# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


# English Punkt tables and WordNet archive from the pinned Cosmos guardrail snapshot.
_CORPUS_SHA256 = {
    "tokenizers/punkt_tab/english/abbrev_types.txt": "92a3e070f43d9b4c5534758ca40ad7343b04e7e29bfe0c2eb658a39445a4f779",
    "tokenizers/punkt_tab/english/collocations.tab": "8e2da1225e4dd2cc9dba261ee231ccb134859e21b46006e7f472c5ee269af0cf",
    "tokenizers/punkt_tab/english/ortho_context.tab": "4bbcca25ed3d3f06c02402abf8419b9f033b8adc06e7b482eca4e45f81a5dc4c",
    "tokenizers/punkt_tab/english/sent_starters.txt": "f3f8535483e1dba487241b764945168123bca3209a9645e59acd1225dc76edac",
    "corpora/wordnet.zip": "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59",
}


@contextmanager
def private_corpus(source):
    with TemporaryDirectory(prefix="cosmos-reference-nltk-") as directory:
        root = Path(directory)
        for filename, expected in _CORPUS_SHA256.items():
            relative = Path(filename)
            with (source / relative).open("rb") as file:
                data = file.read(16 * 1024 * 1024 + 1)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Corpus checksum mismatch: {filename}")
            parent = root
            for part in relative.parent.parts:
                parent = parent / part
                parent.mkdir(mode=0o700, exist_ok=True)
            target = parent / relative.name
            target.touch(mode=0o600, exist_ok=False)
            target.write_bytes(data)
        yield root


@contextmanager
def guardrail_corpus(checker_module, source, monkeypatch):
    import nltk

    with private_corpus(source) as staged, monkeypatch.context() as patch:

        def materialize(path):
            if path != source:
                raise ValueError("Unexpected reference guardrail corpus path")
            return staged

        # Blocklist adds the verified private corpus to this scoped search path.
        patch.setattr(nltk.data, "path", [])
        patch.setattr(checker_module, "_materialize_nltk_data", materialize)
        yield
