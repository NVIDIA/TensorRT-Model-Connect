# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare a small source overlay and official prompt for the VoiceBench profile.

Checkpoints stay in the shared HF cache. The environment contains symlinks,
one modified config, the selected voice and a derived prompt artifact only.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import io
import json
import math
import os
from pathlib import Path
import stat
import sys
import tarfile
import tempfile
import threading
from typing import Iterator

MODEL_REVISION = "fdaf4090a61cb315c138a1faee287ffd6c716309"
DATASET_REVISION = "b02edcef1330480be3a11bd6f7434ac32f05ad08"
TEXT_PROMPT = ("You are a wise and friendly teacher. Answer questions or provide advice in a clear and engaging way. "
               "For multiple-choice questions, say the option letter and its answer. Keep your answer brief.")


def _overlay_lock_roots(source: Path, target: Path) -> list[Path]:
    """Identify the shared HF cache root and reference-env root to lock against concurrent eviction."""
    roots: list[Path] = []
    try:
        src = source.resolve()
    except OSError:
        src = source
    for ancestor in (src, *src.parents):
        if ancestor.name.startswith("models--"):
            roots.append(ancestor.parent)
            break
    try:
        tgt = target.resolve()
    except OSError:
        tgt = target
    for ancestor in (tgt, *tgt.parents):
        if ancestor.name == "trtmc-reference" and ancestor.parent.parent != ancestor.parent:
            roots.append(ancestor.parent.parent)
            break
    else:
        roots.append(tgt.parent)
    return roots


@contextmanager
def _shared_root_locks(roots: list[Path]) -> Iterator[None]:
    """Acquire the shared advisory coordination lock matching ``trtmc_aiperf_qual.retention`` so overlay
    symlink creation serializes against concurrent cache eviction without cross-root lock cycles."""
    if not roots or os.environ.get("TRTMCREF_COORD_LOCK_HELD") == str(os.getppid()):
        yield
        return
    lock_dir = Path(tempfile.gettempdir()) / f"trtmc-retention-locks-{os.getuid()}"
    try:
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        st = os.lstat(lock_dir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
            yield
            return
    except OSError:
        yield
        return
    thread = threading.current_thread()
    held: set[str] = getattr(thread, "_trtmc_coord_locks", None)
    if held is None:
        held = set()
        setattr(thread, "_trtmc_coord_locks", held)
    key = "__trtmc_coord__"
    if key in held:
        yield
        return
    lock_path = lock_dir / "coord.lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_path), flags, 0o600)
    except OSError:
        yield
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise
    held.add(key)
    try:
        yield
    finally:
        held.discard(key)
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def sync_source_overlay(source: Path, target: Path) -> None:
    """Populate ``target`` with symlinks to ``source`` files (except ``config.json``), replacing dangling symlinks."""
    with _shared_root_locks(_overlay_lock_roots(source, target)):
        if not source.is_dir():
            raise FileNotFoundError(f"overlay source snapshot is absent: {source}")
        target.mkdir(parents=True, exist_ok=True)
        for p in source.iterdir():
            if p.name == "config.json":
                continue
            if not p.exists():
                raise FileNotFoundError(f"overlay source entry disappeared before linking: {p}")
            dest = target / p.name
            if dest.is_symlink() and not dest.exists():
                dest.unlink()
            if not dest.exists():
                dest.symlink_to(p)


def main() -> None:
    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download
    import soundfile

    from families.personaplex.reference.prepare import main as prepare_official
    from families.personaplex.system_prompt import prepare

    prepare_official()
    source = Path(snapshot_download("nvidia/personaplex-7b-v1", revision=MODEL_REVISION))
    target = Path(sys.prefix) / "trtmc-reference/personaplex-model"
    sync_source_overlay(source, target)
    voice = target / "NATM1.pt"
    with tarfile.open(source / "voices.tgz") as archive:
        voice.write_bytes(archive.extractfile("voices/NATM1.pt").read())
    prompt = target / "system_prompt.npz"
    metadata = prepare(source, voice, TEXT_PROMPT, "fp16", prompt)
    data = load_dataset("hlt-lab/voicebench", "openbookqa", split="test", revision=DATASET_REVISION)
    data = data.cast_column("audio", Audio(decode=False))
    if len(data) != 455:
        raise ValueError("the pinned VoiceBench OpenBookQA split must contain 455 questions")
    durations = [soundfile.info(io.BytesIO(row["audio"]["bytes"])).duration for row in data]
    required_frames = metadata["frames"] + math.ceil(max(durations) * 12.5) + 125
    capacity = math.ceil(required_frames / 128) * 128
    config = json.loads((source / "config.json").read_text())
    config.update(personaplex_system_prompt="system_prompt.npz", personaplex_benchmark_capacity=capacity,
                  personaplex_listen_before_answer=True)
    (target / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (target / "benchmark-capacity.json").write_text(json.dumps({"dataset_revision": DATASET_REVISION,
        "samples": len(data), "max_question_seconds": max(durations), "prompt_frames": metadata["frames"],
        "reply_frames": 125, "required_frames": required_frames, "capacity": capacity}, indent=2) + "\n")
    print(json.dumps({"source": str(target), "prompt": metadata, "capacity": capacity}))


if __name__ == "__main__":
    main()
