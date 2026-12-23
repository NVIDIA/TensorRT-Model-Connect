# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastSpeech2 Conformer + HiFi-GAN official Transformers reference adapter,
provisioning pinned NLTK resources at startup and matching families/fastspeech2_conformer/tests/test_e2e.py."""

from __future__ import annotations

import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

SAMPLE_RATE = 22050
VOCODER_REPO_ID = "espnet/fastspeech2_conformer_hifigan"
VOCODER_REVISION = "70d3712097eca74aa6782a9f5d7e46203a0f7f04"
_NLTK_ARCHIVES = (
    (
        "corpora",
        "cmudict",
        "https://raw.githubusercontent.com/nltk/nltk_data/8a40d399c7224d897b329689a67a29098d681242/packages/corpora/cmudict.zip",
    ),
    (
        "taggers",
        "averaged_perceptron_tagger",
        "https://raw.githubusercontent.com/nltk/nltk_data/8a40d399c7224d897b329689a67a29098d681242/packages/taggers/averaged_perceptron_tagger.zip",
    ),
    (
        "taggers",
        "averaged_perceptron_tagger_eng",
        "https://raw.githubusercontent.com/nltk/nltk_data/8a40d399c7224d897b329689a67a29098d681242/packages/taggers/averaged_perceptron_tagger_eng.zip",
    ),
)


def _ensure_nltk_data(root: Path) -> tempfile.TemporaryDirectory[str] | None:
    import nltk

    def _present(subdir: str, name: str) -> bool:
        for cand in (f"{subdir}/{name}", f"{subdir}/{name}.zip"):
            try:
                nltk.data.find(cand)
                return True
            except LookupError:
                continue
        return False

    missing = [(s, n, u) for s, n, u in _NLTK_ARCHIVES if not _present(s, n)]
    if not missing:
        return None
    tmp = tempfile.TemporaryDirectory(prefix="trtmc-fs2-ref-nltk-")
    tmp_root = Path(tmp.name).resolve()
    staged_root = root / "nltk_data"
    for subdir, name, url in missing:
        parent = (tmp_root / subdir).resolve()
        parent.mkdir(parents=True, exist_ok=True)
        staged_zip = staged_root / subdir / f"{name}.zip"
        if staged_zip.is_file():
            archive_path = staged_zip
        else:
            archive_path = parent / f"{name}.zip"
            req = urllib.request.Request(url, headers={"User-Agent": "trtmc-fastspeech2/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                archive_path.write_bytes(resp.read())
        with zipfile.ZipFile(archive_path) as zf:
            names = [m.filename for m in zf.infolist() if m.filename]
            has_prefix = all(fn == name or fn.startswith(f"{name}/") for fn in names)
            extract_root = (parent if has_prefix else (parent / name)).resolve()
            extract_root.mkdir(parents=True, exist_ok=True)
            for member in zf.infolist():
                target = (extract_root / member.filename).resolve()
                if not target.is_relative_to(extract_root):
                    raise ValueError(f"unsafe NLTK archive entry: {member.filename}")
            zf.extractall(extract_root)
        if archive_path.parent == parent:
            archive_path.unlink(missing_ok=True)
    nltk.data.path.insert(0, str(tmp_root))
    return tmp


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
        self._nltk_tmp = _ensure_nltk_data(root)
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
        observation = self.host.tensor_observation(samples, artifact_base)
        seconds = int(samples.shape[-1]) / float(SAMPLE_RATE)
        return self.host.invocation(
            {**observation, "sample_rate": SAMPLE_RATE, "audio_seconds": seconds},
            model_ms,
            realtime_factor=seconds / (model_ms / 1000.0) if model_ms > 0 else None,
        )
