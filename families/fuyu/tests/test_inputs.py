# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest
from tokenizers import Tokenizer as ReferenceTokenizer, decoders, models, normalizers


@pytest.fixture
def probe():
    path = os.environ.get("TRTMC_NATIVE_BUILD_DIR")
    if not path:
        pytest.skip("Set TRTMC_NATIVE_BUILD_DIR for Fuyu native input tests")
    target = Path(path) / "fuyu_input_probe"
    assert target.is_file(), f"Fuyu native input probe is missing: {target}"
    return target


def run_probe(probe, request, *args):
    return json.loads(
        subprocess.check_output([probe, *args], input=json.dumps(request), text=True)
    )


@pytest.mark.parametrize(("height", "width"), [(3, 5), (21, 37), (52, 7), (11, 44)])
def test_native_image_patches_match_bilinear_rgb_reference(probe, height, width):
    pixels = np.random.default_rng(17).integers(0, 256, (height, width, 3), dtype=np.uint8)
    patch, target_h, target_w = 2, 8, 12
    scale = min(1.0, target_h / height, target_w / width)
    resized = np.asarray(
        Image.fromarray(pixels).resize(
            (int(width * scale), int(height * scale)), Image.Resampling.BILINEAR
        )
    )
    h, w = resized.shape[:2]
    rows, cols = (h + 1) // 2, (w + 1) // 2
    padded = np.pad(resized, ((0, rows * 2 - h), (0, cols * 2 - w), (0, 0)), constant_values=1)
    reference = (padded / 255).astype(np.float32)
    reference = (reference - np.float32(0.5)) / np.float32(0.5)
    reference = reference.reshape(rows, patch, cols, patch, 3).transpose(0, 2, 1, 3, 4)
    actual = run_probe(
        probe,
        dict(
            pixels=pixels.ravel().tolist(), height=height, width=width,
            target_height=target_h, target_width=target_w, patch=patch,
        ),
    )
    assert (actual["rows"], actual["columns"]) == (rows, cols)
    np.testing.assert_array_equal(np.asarray(actual["values"], np.float32), reference.ravel())


def test_native_unigram_preserves_spaces_and_byte_fallback(probe, tmp_path):
    vocab = [
        ("<unk>", 0.0), ("<s>", 0.0), ("|ENDOFTEXT|", 0.0), ("▁", -4.0),
        ("a", -2.0), ("b", -3.0), ("ab", -2.0), ("▁ab", -1.0), ("aa", -4.0),
        ("▁▁", -3.0), ("\n", -4.0), ("a▁", -2.0),
    ] + [(f"<0x{i:02X}>", -10.0) for i in range(256)]
    oracle = ReferenceTokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=True))
    oracle.add_special_tokens(["<unk>", "|ENDOFTEXT|"])
    oracle.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    oracle.decoder = decoders.Sequence(
        [decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse(),
         decoders.Strip(" ", 1, 0)]
    )
    asset = tmp_path / "tokenizer.json"
    asset.write_text(json.dumps(vocab), encoding="utf-8")
    prompts = ["", "ab", "aaaab", "  a b\n", "a<unk>  b", "a🫩", "éa你", "b|ENDOFTEXT|a"]
    actual = run_probe(probe, dict(vocab=len(vocab), eos=2, budget=128, prompts=prompts), asset)
    ids = [oracle.encode(prompt, add_special_tokens=False).ids for prompt in prompts]
    assert actual == [{"ids": row, "text": oracle.decode(row)} for row in ids]


def test_image_newlines_precede_bos_text_and_begin_answer(probe, tmp_path):
    vocab = [("<unk>", 0.0), ("<s>", 0.0), ("|ENDOFTEXT|", 0.0), ("▁", -1.0),
             ("x", -1.0), ("▁x", -1.0), ("|SPEAKER|", 0.0), ("|NEWLINE|", 0.0)]
    vocab += [(f"<0x{i:02X}>", -10.0) for i in range(256)]
    asset = tmp_path / "tokenizer.json"
    asset.write_text(json.dumps(vocab), encoding="utf-8")
    result = run_probe(probe, dict(vocab=len(vocab), eos=2, budget=11, prompts=["x"],
                                   grid=[2, 3], image=6, newline=7, bos=1, answer=12), asset)
    assert result == [[6, 6, 6, 7, 6, 6, 6, 7, 1, 5, 12]]
