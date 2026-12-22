# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the pi0 native reference environment: download the public PaliGemma tokenizer.model copy."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

PUBLIC_COPY = "https://storage.googleapis.com/big_vision/paligemma_tokenizer.model?generation=1711547605575873"
TOKENIZER_FILE = "tokenizer.model"


def main() -> int:
    destination = Path(sys.prefix) / "trtmc-reference" / "pi0-paligemma-tokenizer"
    target = destination / TOKENIZER_FILE
    if target.is_file() and target.stat().st_size > 0:
        return 0
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="pi0-tok.", dir=destination.parent))
    try:
        with urllib.request.urlopen(PUBLIC_COPY, timeout=600) as response:
            data = response.read()
        if not data:
            raise RuntimeError("downloaded empty PaliGemma tokenizer.model")
        (temporary / TOKENIZER_FILE).write_bytes(data)
        if destination.exists():
            shutil.rmtree(destination)
        temporary.rename(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
