# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only exact-ID checks against the independent tokenizers Unigram implementation."""

import argparse
from pathlib import Path
import string
import subprocess
import tempfile

from tokenizers import Tokenizer, models, pre_tokenizers


def vocabulary():
    vocab = [("<unk>", 0.0), ("▁", -1.0), (".", -1.0)]
    vocab += [(character, -1.0) for character in string.ascii_letters if character != "w"]
    vocab += [(f"<0x{byte:02X}>", -10.0) for byte in range(256)]
    while len(vocab) < 4000:
        vocab.append((f"<unused_{len(vocab)}>", -100.0))
    return vocab


def compare(binary, tokenizer, path, text, prepared):
    expected = tokenizer.encode(prepared)
    native = subprocess.run([str(binary), str(path), text], capture_output=True, text=True)
    assert native.returncode == 0, (text, native.stderr)
    actual = [int(value) for value in native.stdout.split()]
    assert actual == expected.ids, (text, actual, expected.ids, expected.tokens)
    print(f"PASS {text!r}: {actual}")
    return expected


def check_synthetic(binary, directory):
    cases = [
        ("ordinary", {}, "Hello.", "Hello."),
        ("byte", {}, "Hello world.", "Hello world."),
        ("adjacent", {}, "Hello www.", "Hello www."),
        ("words", {}, "Hello world. world.", "Hello world. world."),
        ("prepared", {}, "  hello   world ", "Hello world."),
        ("punctuation", {}, "Hello, world!", "Hello, world!"),
        ("uppercase", {"W": ("<unused_W>", -100.0)}, "world", "World."),
        ("marker", {"▁": ("<unused_marker>", -100.0)}, "Hello world.", "Hello world."),
        (
            "known-character",
            {"<unused_3999>": ("w", -20.0), "<0x77>": ("<0x77>", 100.0)},
            "Hello world.",
            "Hello world.",
        ),
        (
            "unknown-path",
            {"<unused_3999>": ("world", -100.0), "<unused_3998>": ("orld", 20.0)},
            "Hello world.",
            "Hello world.",
        ),
        (
            "known-path",
            {"<unused_3999>": ("world", -100.0), "<unused_3998>": ("orld", 0.0)},
            "Hello world.",
            "Hello world.",
        ),
    ]
    for name, changes, text, prepared in cases:
        vocab = [changes.get(piece, (piece, score)) for piece, score in vocabulary()]
        tokenizer = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=True))
        tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
        path = directory / f"{name}.json"
        tokenizer.save(str(path))
        expected = compare(binary, tokenizer, path, text, prepared)
        if name in {"byte", "unknown-path"}:
            assert "<0x77>" in expected.tokens
        if name in {"known-character", "known-path"}:
            assert "<0x77>" not in expected.tokens

    path = directory / "byte.json"
    for text in ("", "   ", "hello; world", "héllo", "hello\x01"):
        native = subprocess.run([str(binary), str(path), text], capture_output=True, text=True)
        assert native.returncode != 0 and "Phonon" in native.stderr, (text, native.stderr)
    print("PASS unsupported-input rejection")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args()
    binary = args.binary.resolve()
    assert binary.is_file(), binary
    with tempfile.TemporaryDirectory(prefix="phonon-tokenizer-") as temporary:
        check_synthetic(binary, Path(temporary))
    if args.tokenizer_json:
        path = args.tokenizer_json.resolve()
        tokenizer = Tokenizer.from_file(str(path))
        for text, prepared in (
            ("Hello world.", "Hello world."),
            ("  hello   world ", "Hello world."),
            ("Hello from Phonon.", "Hello from Phonon."),
            ("The quick brown fox jumps over the lazy dog.", "The quick brown fox jumps over the lazy dog."),
            ("Hello, world!", "Hello, world!"),
        ):
            compare(binary, tokenizer, path, text, prepared)


if __name__ == "__main__":
    main()
