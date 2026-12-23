# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastSpeech2 Conformer + HiFi-GAN official Transformers reference adapter,
provisioning SHA-256-verified NLTK resources into private directories at startup."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import tempfile
import urllib.parse
import urllib.request
import weakref
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 22050
VOCODER_REPO_ID = "espnet/fastspeech2_conformer_hifigan"
VOCODER_REVISION = "70d3712097eca74aa6782a9f5d7e46203a0f7f04"
_MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
_MAX_EXTRACTED_BYTES = 64 * 1024 * 1024
_MAX_ARCHIVE_ENTRIES = 256
_NLTK_ARCHIVES = (
    (
        "corpora",
        "cmudict",
        True,
        "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/corpora/cmudict.zip",
        "d07cca47fd72ad32ea9d8ad1219f85301eeaf4568f8b6b73747506a71fb5afd6",
    ),
    (
        "taggers",
        "averaged_perceptron_tagger",
        True,
        "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/taggers/averaged_perceptron_tagger.zip",
        "e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9",
    ),
    (
        "taggers",
        "averaged_perceptron_tagger_eng",
        False,
        "https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages/taggers/averaged_perceptron_tagger_eng.zip",
        "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b",
    ),
)


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlparse(newurl).scheme != "https":
            raise ValueError(f"refusing non-HTTPS redirect: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _mkdir_private(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _read_bounded_bytes(stream: Any, limit: int, label: str) -> bytes:
    buf = bytearray()
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
        if len(buf) + len(chunk) > limit:
            raise ValueError(f"{label} exceeds {limit} byte safety cap")
        buf.extend(chunk)
    return bytes(buf)


def _read_staged_archive(path: Path, root: Path) -> bytes | None:
    resolved_root = root.resolve()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        if st.st_uid not in (os.geteuid(), 0) or (st.st_mode & 0o022) != 0:
            return None
        if not path.resolve().is_relative_to(resolved_root):
            return None
        if st.st_size > _MAX_ARCHIVE_BYTES:
            raise ValueError(f"staged NLTK archive exceeds {_MAX_ARCHIVE_BYTES} bytes: {path}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return _read_bounded_bytes(handle, _MAX_ARCHIVE_BYTES, str(path))
    finally:
        if fd >= 0:
            os.close(fd)


def _extract_verified_zip(
    raw: bytes, expected_sha256: str, parent: Path, name: str, *, keep_zip: bool
) -> None:
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise ValueError(
            f"NLTK archive {name} SHA-256 mismatch: got {digest}, expected {expected_sha256}"
        )
    if keep_zip:
        zip_path = parent / f"{name}.zip"
        zip_path.write_bytes(raw)
        os.chmod(zip_path, 0o600)
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        members = zf.infolist()
        if len(members) > _MAX_ARCHIVE_ENTRIES:
            raise ValueError(f"NLTK archive {name} exceeds {_MAX_ARCHIVE_ENTRIES} entries")
        names = [m.filename for m in members if m.filename]
        has_prefix = all(fn == name or fn.startswith(f"{name}/") for fn in names)
        extract_root = (parent if has_prefix else (parent / name)).resolve()
        _mkdir_private(extract_root)
        total_written = 0
        for member in members:
            if not member.filename:
                continue
            mode = (member.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"refusing symlink entry in NLTK archive: {member.filename}")
            target = (extract_root / member.filename).resolve()
            if not target.is_relative_to(extract_root):
                raise ValueError(f"unsafe NLTK archive entry: {member.filename}")
            if member.is_dir():
                _mkdir_private(target)
                continue
            _mkdir_private(target.parent)
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > _MAX_EXTRACTED_BYTES:
                        raise ValueError(
                            f"NLTK archive {name} exceeds {_MAX_EXTRACTED_BYTES} decompressed bytes"
                        )
                    dst.write(chunk)
            os.chmod(target, 0o600)


def _cleanup_nltk_path(path_str: str, tmp: tempfile.TemporaryDirectory[str]) -> None:
    try:
        import nltk

        while path_str in nltk.data.path:
            nltk.data.path.remove(path_str)
    finally:
        tmp.cleanup()


def _ensure_nltk_data(root: Path, owner: Any) -> None:
    import nltk

    def _present(subdir: str, name: str, need_zip: bool) -> bool:
        candidates = (f"{subdir}/{name}.zip",) if need_zip else (f"{subdir}/{name}",)
        for cand in candidates:
            try:
                nltk.data.find(cand)
                return True
            except LookupError:
                continue
        return False

    missing = [(s, n, z, u, h) for s, n, z, u, h in _NLTK_ARCHIVES if not _present(s, n, z)]
    if not missing:
        return
    tmp = tempfile.TemporaryDirectory(prefix="trtmc-fs2-ref-nltk-")
    tmp_root = Path(tmp.name).resolve()
    os.chmod(tmp_root, 0o700)
    staged_root = root / "nltk_data"
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler)
    try:
        for subdir, name, keep_zip, url, expected_sha256 in missing:
            parent = (tmp_root / subdir).resolve()
            _mkdir_private(parent)
            raw = _read_staged_archive(staged_root / subdir / f"{name}.zip", root)
            if raw is None:
                req = urllib.request.Request(url, headers={"User-Agent": "trtmc-fastspeech2/1.0"})
                with opener.open(req, timeout=120) as resp:
                    raw = _read_bounded_bytes(resp, _MAX_ARCHIVE_BYTES, url)
            _extract_verified_zip(raw, expected_sha256, parent, name, keep_zip=keep_zip)
    except Exception:
        tmp.cleanup()
        raise
    path_str = str(tmp_root)
    nltk.data.path.insert(0, path_str)
    weakref.finalize(owner, _cleanup_nltk_path, path_str, tmp)


class Adapter:
    def __init__(self, spec: Any, host: Any) -> None:
        import torch
        from tensorrt_model_connect.model_support import resolve_model
        from transformers import (
            FastSpeech2ConformerHifiGan,
            FastSpeech2ConformerModel,
            FastSpeech2ConformerTokenizer,
        )

        self.spec, self.host, self.torch = spec, host, torch
        root = resolve_model(spec.model, spec.revision)
        _ensure_nltk_data(root, self)
        vocoder_dir = (
            root / "vocoder"
            if (root / "vocoder").is_dir()
            else resolve_model(VOCODER_REPO_ID, VOCODER_REVISION)
        )
        torch.set_float32_matmul_precision("highest")
        self.tokenizer = FastSpeech2ConformerTokenizer.from_pretrained(root, local_files_only=True)
        self.model = (
            FastSpeech2ConformerModel.from_pretrained(root, dtype=spec.dtype, local_files_only=True)
            .to(spec.device)
            .eval()
        )
        self.vocoder = (
            FastSpeech2ConformerHifiGan.from_pretrained(
                vocoder_dir, dtype=spec.dtype, local_files_only=True
            )
            .to(spec.device)
            .eval()
        )

    def invoke(self, request: Mapping[str, Any], artifact_base: Path) -> Any:
        torch = self.torch
        text = str(self.host.required(request, "prompt"))
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.spec.device)

        def run() -> np.ndarray:
            with torch.inference_mode():
                spectrogram = self.model(ids, return_dict=True).spectrogram
                waveform = self.vocoder(spectrogram)
                return np.asarray(waveform.float().cpu().numpy(), dtype=np.float32).reshape(-1)

        samples, model_ms = self.host.timed(run)
        if samples.size == 0 or not np.isfinite(samples).all():
            raise self.host.Error("FastSpeech2 Conformer reference returned invalid audio samples")
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
