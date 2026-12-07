# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ALIGN encoder topology and preprocessing tests."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tensorrt_model_connect.build import BuildRequest

from families.align import model

from families.align.config import blocks, validate_preprocessor


def test_stride_resets_and_odd_padding_follows_reference_block_index():
    config = dict(
        in_channels=[32, 16],
        out_channels=[16, 24],
        kernel_sizes=[3, 5],
        num_block_repeats=[1, 1],
        depth_coefficient=1.1,
        width_coefficient=2,
        depth_divisor=8,
        strides=[1, 2],
        expand_ratios=[1, 6],
        depthwise_padding=[2],
    )
    first, repeat, downsample, last = blocks(config)
    assert (first.inputs, first.outputs, first.residual) == (64, 32, False)
    assert (repeat.inputs, repeat.outputs, repeat.residual) == (32, 32, True)
    assert (downsample.stride, downsample.pre_padding, downsample.post_padding) == (2, 2, 2)
    assert (last.stride, last.pre_padding, last.post_padding, last.residual) == (1, 2, 2, True)
    config["depthwise_padding"] = []
    assert blocks(config)[2].pre_padding == 1


def test_preprocessor_rejects_a_different_scaling_contract():
    config = {
        "do_resize": True,
        "do_center_crop": True,
        "do_rescale": True,
        "do_normalize": False,
        "include_top": False,
        "rescale_offset": True,
        "rescale_factor": 2 / 255,
        "resample": 2,
        "size": {"height": 346, "width": 346},
        "crop_size": {"height": 289, "width": 289},
    }
    validate_preprocessor(config, 289)
    config["rescale_offset"] = False
    with pytest.raises(ValueError, match="rescale_offset"):
        validate_preprocessor(config, 289)


@pytest.fixture
def build_with_tokenizer(tmp_path, monkeypatch):
    config = {
        "do_lower_case": True,
        "do_basic_tokenize": True,
        "tokenize_chinese_chars": True,
        "model_max_length": 64,
    }
    tokens = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"vocab_size": len(tokens)}, "projection_dim": 640}),
        encoding="utf-8",
    )
    (tmp_path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(model, "_validate_config", Mock())
    monkeypatch.setattr(model, "validate_preprocessor", Mock())
    monkeypatch.setattr(model, "_engine", Mock(return_value=b"engine"))
    temperature = SimpleNamespace(item=lambda: 1.0, dtype=None)
    torch = SimpleNamespace(float32="float32", load=Mock(return_value={"temperature": temperature}))
    monkeypatch.setitem(sys.modules, "torch", torch)
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "test.bundle",
        family="align",
        task="text_image_to_relevance",
        precision="fp32",
    )

    def run(settings, vocab):
        (tmp_path / "tokenizer_config.json").write_text(
            json.dumps(config | settings), encoding="utf-8"
        )
        (tmp_path / "vocab.txt").write_bytes(vocab)
        writer = Mock()
        model.build(request, writer)
        return writer

    return run, tokens


@pytest.mark.parametrize("setting", ["padding_side", "truncation_side"])
@pytest.mark.parametrize("side", ["left", None])
def test_build_rejects_unsupported_tokenizer_side(build_with_tokenizer, setting, side):
    build, tokens = build_with_tokenizer
    with pytest.raises(ValueError, match=setting):
        build({setting: side}, "\n".join(tokens).encode())


def test_build_packages_crlf_vocabulary_as_lf(build_with_tokenizer):
    build, tokens = build_with_tokenizer
    output = build({}, ("\r\n".join(tokens) + "\r\n").encode())
    output.add_bytes.assert_any_call("vocab.txt", ("\n".join(tokens) + "\n").encode())


def test_build_rejects_empty_vocabulary_entry(build_with_tokenizer):
    build, tokens = build_with_tokenizer
    with pytest.raises(ValueError, match="vocabulary"):
        build({}, ("\n".join((*tokens[:-1], "")) + "\n").encode())
