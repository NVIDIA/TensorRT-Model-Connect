# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stage the PeptideCLM RoFormer checkpoint and its pinned external SmilesPE tokenizer files."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

HF_REPO = "aaronfeller/PeptideCLM-23M-all"
HF_REVISION = "a0847d8231d236645a2c4f629590118716c6fdda"
EXTERNAL_FILES = (
    (
        "tokenizer/new_vocab.txt",
        "https://raw.githubusercontent.com/AaronFeller/PeptideCLM/91f82e9715eabd185e59d80cabb47e2fb650d90f/tokenizer/new_vocab.txt",
    ),
    (
        "tokenizer/new_splits.txt",
        "https://raw.githubusercontent.com/AaronFeller/PeptideCLM/91f82e9715eabd185e59d80cabb47e2fb650d90f/tokenizer/new_splits.txt",
    ),
)


def _materialize_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.rglob("*"):
        rel = item.relative_to(src)
        target = dst / rel
        if item.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        resolved = item.resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        try:
            os.link(resolved, target)
        except OSError:
            shutil.copy2(resolved, target)


def _download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            tmp.write_bytes(resp.read())
        tmp.replace(dst)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> int:
    from huggingface_hub import constants, snapshot_download

    if len(sys.argv) < 2:
        raise SystemExit("usage: prepare.py <reference_env_dir>")
    env_dir = Path(sys.argv[1])
    stage = env_dir / "trtmc-reference" / "peptideclm-23m-all"
    ready_files = [stage / "config.json", stage / "pytorch_model.bin", *(stage / rel for rel, _ in EXTERNAL_FILES)]
    if all(p.is_file() and p.stat().st_size > 0 for p in ready_files):
        return 0
    snapshot = Path(
        snapshot_download(HF_REPO, revision=HF_REVISION, local_files_only=constants.HF_HUB_OFFLINE)
    )
    _materialize_tree(snapshot, stage)
    for rel, url in EXTERNAL_FILES:
        target = stage / rel
        if not target.is_file() or target.stat().st_size == 0:
            if constants.HF_HUB_OFFLINE:
                raise RuntimeError(f"missing staged RoFormer tokenizer file in offline mode: {target}")
            _download_file(url, target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
