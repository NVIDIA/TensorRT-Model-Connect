# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare the Isaac GR00T N1.7 LIBERO-10 qualification environment:
- ``<env>/trtmc-reference/isaac-groot``: pinned NVIDIA/Isaac-GR00T source checkout;
- ``<env>/trtmc-reference/qwen3-vl-2b-instruct``: pinned public Qwen3-VL-2B-Instruct files;
- ``<env>/trtmc-reference/isaac-libero10-root/isaac-libero10``: staged LIBERO-10 checkpoint and tokenizer
  matching the catalog manifest's ``checkpoint_subdir`` and ``external_files`` layout.

Staged files are hardlinked to their resolved blobs (falling back to copies across filesystems) so they
remain valid even if ``hf_cache: delete_unused`` later removes the Hub cache entries."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

ISAAC_PACKAGES = (
    "transformers==4.57.3",
    "diffusers==0.35.1",
    "peft==0.17.1",
    "albumentations==1.4.18",
    "opencv-python-headless>=4.5,<4.13",
    "dm-tree",
    "einops==0.8.1",
    "omegaconf==2.3.0",
    "tyro==0.9.17",
    "pydantic",
    "termcolor==3.2.0",
    "pandas==2.2.3",
    "msgpack==1.1.0",
    "msgpack-numpy==0.4.8",
    "lmdb==1.7.5",
    "pyarrow",
    "av",
    "scipy==1.15.3",
    "gymnasium==1.2.2",
)
ISAAC_REPO_COMMIT = "23ace64f17aa5015259b8609d371eb61a357c776"
ISAAC_TARBALL = f"https://github.com/NVIDIA/Isaac-GR00T/archive/{ISAAC_REPO_COMMIT}.tar.gz"
MODEL_REPO = "nvidia/GR00T-N1.7-LIBERO"
MODEL_REVISION = "658540327860f93dd2cb9c1ed3e3b10fb792a0eb"
MODEL_FILES = (
    "config.json",
    "embodiment_id.json",
    "model.safetensors.index.json",
    "processor_config.json",
    "statistics.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
)
TOKENIZER_REPO = "Qwen/Qwen3-VL-2B-Instruct"
TOKENIZER_REVISION = "89644892e4d85e24eaac8bacfd4f463576704203"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")
QWEN_REQUIRED_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")

REF_ROOT = Path(sys.prefix) / "trtmc-reference"
ISAAC_CODE_DIR = REF_ROOT / "isaac-groot"
QWEN_DIR = REF_ROOT / "qwen3-vl-2b-instruct"
CHECKPOINT_ROOT = REF_ROOT / "isaac-libero10-root"
CHECKPOINT_DIR = CHECKPOINT_ROOT / "isaac-libero10"


def _materialize_file(source: Path, destination: Path) -> None:
    """Materialize ``source`` independently of Hub cache deletion via hardlink or copy."""
    resolved = source.resolve(strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        destination.unlink()
    try:
        os.link(resolved, destination)
    except OSError:
        shutil.copy2(resolved, destination)


def _stage_isaac_source() -> None:
    if (ISAAC_CODE_DIR / "gr00t/model/gr00t_n1d7/gr00t_n1d7.py").is_file():
        return
    REF_ROOT.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="isaac-groot.", dir=REF_ROOT))
    try:
        archive = work / "isaac.tar.gz"
        with urllib.request.urlopen(ISAAC_TARBALL, timeout=600) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            prefix = f"Isaac-GR00T-{ISAAC_REPO_COMMIT}/"
            extracted = work / "src"
            extracted.mkdir()
            for member in members:
                if not member.name.startswith(prefix):
                    continue
                rel = member.name[len(prefix):]
                if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                    continue
                target = extracted / rel
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tar.extractfile(member)
                    if src is not None:
                        with src, target.open("wb") as handle:
                            shutil.copyfileobj(src, handle)
        shutil.rmtree(ISAAC_CODE_DIR, ignore_errors=True)
        extracted.rename(ISAAC_CODE_DIR)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _stage_checkpoints() -> None:
    qwen_ready = QWEN_DIR.is_dir() and not QWEN_DIR.is_symlink() and all(
        (QWEN_DIR / name).is_file() and not (QWEN_DIR / name).is_symlink() for name in QWEN_REQUIRED_FILES
    )
    ckpt_ready = all(
        (CHECKPOINT_DIR / name).is_file() and not (CHECKPOINT_DIR / name).is_symlink() for name in MODEL_FILES
    ) and all(
        (CHECKPOINT_DIR / "tokenizer" / name).is_file() and not (CHECKPOINT_DIR / "tokenizer" / name).is_symlink()
        for name in TOKENIZER_FILES
    )
    if qwen_ready and ckpt_ready:
        return

    from huggingface_hub import snapshot_download

    def _acquire_snapshot(repo_id: str, revision: str, allow_patterns: list[str] | None = None) -> tuple[Path, Path | None]:
        """Reuse an already-cached Hub snapshot if present; otherwise download into a temporary cache
        owned by preparation so ``hf_cache: delete_unused`` never inherits untracked repositories."""
        try:
            return Path(snapshot_download(
                repo_id, revision=revision, allow_patterns=allow_patterns, local_files_only=True,
            )), None
        except Exception:  # noqa: BLE001 - cache miss falls back to private temporary Hub cache
            temp_cache = Path(tempfile.mkdtemp(prefix="isaac-hf.", dir=REF_ROOT))
            try:
                snap = Path(snapshot_download(
                    repo_id, revision=revision, allow_patterns=allow_patterns, cache_dir=str(temp_cache),
                ))
            except Exception:
                shutil.rmtree(temp_cache, ignore_errors=True)
                raise
            return snap, temp_cache

    qwen_temp: Path | None = None
    model_temp: Path | None = None
    try:
        if not qwen_ready:
            qwen_snap, qwen_temp = _acquire_snapshot(TOKENIZER_REPO, TOKENIZER_REVISION)
            REF_ROOT.mkdir(parents=True, exist_ok=True)
            work_qwen = Path(tempfile.mkdtemp(prefix="qwen3-vl.", dir=REF_ROOT))
            try:
                for item in qwen_snap.iterdir():
                    if item.is_file():
                        _materialize_file(item, work_qwen / item.name)
                if QWEN_DIR.is_symlink():
                    QWEN_DIR.unlink()
                elif QWEN_DIR.is_dir():
                    shutil.rmtree(QWEN_DIR)
                work_qwen.rename(QWEN_DIR)
            finally:
                shutil.rmtree(work_qwen, ignore_errors=True)

        if not ckpt_ready:
            model_root, model_temp = _acquire_snapshot(
                MODEL_REPO, MODEL_REVISION, [f"libero_10/{name}" for name in MODEL_FILES],
            )
            model_snap = model_root / "libero_10"
            CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
            (CHECKPOINT_DIR / "tokenizer").mkdir(parents=True, exist_ok=True)
            for name in MODEL_FILES:
                _materialize_file(model_snap / name, CHECKPOINT_DIR / name)
            for name in TOKENIZER_FILES:
                _materialize_file(QWEN_DIR / name, CHECKPOINT_DIR / "tokenizer" / name)
    finally:
        for temp in (qwen_temp, model_temp):
            if temp is not None:
                shutil.rmtree(temp, ignore_errors=True)


def _install_isaac_packages() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *ISAAC_PACKAGES],
        check=True,
    )


def main() -> int:
    _install_isaac_packages()
    _stage_isaac_source()
    _stage_checkpoints()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
