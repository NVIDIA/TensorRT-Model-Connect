# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Hunyuan Video tokenizer export and qualification reference helpers."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from families.hunyuan_video.reference.inputs import LATENT_SHAPE, records
from families.hunyuan_video.reference.validation import check_hunyuan_video_parity
from families.hunyuan_video.tokenizers import _CLIP_BPE_MERGES, descriptions


def _write_tokenizer_fixture(root: Path, *, llama_overrides: dict | None = None) -> None:
    tok_dir = root / "tokenizer"
    clip_dir = root / "tokenizer_2"
    tok_dir.mkdir(parents=True)
    clip_dir.mkdir(parents=True)
    llama = {
        "normalizer": None,
        "added_tokens": [],
        "model": {
            "type": "BPE",
            "unk_token": None,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": {"a": 0, "b": 1},
            "merges": ["a b"],
        },
    }
    if llama_overrides:
        llama.update(llama_overrides)
    (tok_dir / "tokenizer.json").write_text(json.dumps(llama), encoding="utf-8")
    (clip_dir / "vocab.json").write_text(
        json.dumps({"<|startoftext|>": 49406, "<|endoftext|>": 49407, "a": 0, "b": 1}),
        encoding="utf-8",
    )
    merge_lines = ["#version: 0.2"] + [f"t{i} u{i}" for i in range(_CLIP_BPE_MERGES)]
    (clip_dir / "merges.txt").write_text("\n".join(merge_lines) + "\n", encoding="utf-8")


def test_descriptions_reads_published_assets_without_transformers_or_ftfy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_tokenizer_fixture(tmp_path)
    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name.startswith(("transformers", "ftfy")):
            raise ModuleNotFoundError(f"blocked import: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    llama, clip, entities = descriptions(tmp_path)
    assert llama["normalizer"] is None
    assert llama["model"]["ignore_merges"] is True
    assert clip["vocab"]["<|startoftext|>"] == 49406
    assert len(clip["merges"]) == _CLIP_BPE_MERGES
    assert clip["merges"][0] == ["t0", "u0"]
    assert entities["amp;"] == "&"
    assert entities["lt;"] == "<"


def test_descriptions_rejects_non_conforming_llama_tokenizer(tmp_path: Path) -> None:
    _write_tokenizer_fixture(tmp_path, llama_overrides={"normalizer": {"type": "NFC"}})
    with pytest.raises(ValueError, match="published Llama byte BPE tokenizer"):
        descriptions(tmp_path)


def test_reference_inputs_emit_four_fixed_latent_records() -> None:
    items = records(4)
    assert len(items) == 4
    for item in items:
        req = item["request"]
        assert (req["height"], req["width"], req["num_frames"]) == (64, 64, 5)
        assert "$file" in req["initial_latents_path"]
        assert req["initial_latents_path"]["$file"]["suffix"] == ".f32"
    assert int(np.prod(LATENT_SHAPE)) == 2048


def test_check_hunyuan_video_parity_accepts_matching_frames_and_rejects_drift(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    frames = rng.uniform(0.05, 0.95, size=(5, 64, 64, 3)).astype(np.float32)
    ref_path = tmp_path / "ref.npy"
    np.save(ref_path, frames)

    png_paths = []
    rgb8 = np.floor(np.clip(frames, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    for idx in range(5):
        path = tmp_path / f"frame_{idx}.png"
        Image.fromarray(rgb8[idx], mode="RGB").save(path)
        png_paths.append(str(path))

    gate = {
        "expected_frames": 5,
        "expected_height": 64,
        "expected_width": 64,
        "min_psnr_db": 35.0,
        "min_std": 2.5,
    }
    ok, detail = check_hunyuan_video_parity(
        {"image_artifacts": png_paths}, {"artifact": str(ref_path)}, gate
    )
    assert ok is True, detail

    corrupted = tmp_path / "corrupted.npy"
    np.save(corrupted, np.clip(1.0 - frames, 0.0, 1.0))
    ok_bad, _ = check_hunyuan_video_parity(
        {"artifact": str(corrupted)}, {"artifact": str(ref_path)}, gate
    )
    assert ok_bad is False

    flat = tmp_path / "flat.npy"
    np.save(flat, np.full_like(frames, 0.5))
    ok_flat, _ = check_hunyuan_video_parity(
        {"artifact": str(flat)}, {"artifact": str(ref_path)}, gate
    )
    assert ok_flat is False

    short = tmp_path / "short.npy"
    np.save(short, frames[:3])
    ok_short, _ = check_hunyuan_video_parity(
        {"artifact": str(short)}, {"artifact": str(ref_path)}, gate
    )
    assert ok_short is False
