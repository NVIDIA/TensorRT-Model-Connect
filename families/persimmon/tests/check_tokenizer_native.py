# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the native tokenizer boundary with valid SentencePiece files."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

from tokenizer_fixture import train_model


def run(probe, path, model, prompts):
    path.write_bytes(model.SerializeToString())
    bos = next(i for i, piece in enumerate(model.pieces) if piece.piece == "|ENDOFTEXT|")
    return subprocess.run(
        [probe, path, str(len(model.pieces)), str(bos)],
        input=json.dumps(prompts) + "\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=20,
    ), bos


def main(probe):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model"
        ordinary = train_model("identity")
        repeats = 1000
        prompts = ["<unk>" * repeats, "|ENDOFTEXT|" * repeats, "<unk>|ENDOFTEXT|<unk>"]
        result, bos = run(probe, path, ordinary, prompts)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == [
            [bos, *([0] * repeats)],
            [bos] * (1 + repeats),
            [bos, 0, bos, 0],
        ]

        normalized = train_model("nmt_nfkc")
        assert normalized.normalizer_spec.precompiled_charsmap
        for field in ("normalizer_spec", "denormalizer_spec"):
            model = type(ordinary)()
            model.CopyFrom(ordinary)
            getattr(model, field).CopyFrom(normalized.normalizer_spec)
            result, _ = run(probe, path, model, [])
            assert result.returncode == 1 and "precompiled normalization" in result.stderr, field


if __name__ == "__main__":
    main(sys.argv[1])
