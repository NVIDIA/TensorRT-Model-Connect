# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for Reformer config parsing, weight validation, and build option checks."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from families.reformer.config import load_config, parse_config, parse_json_object
from families.reformer.model import build, runtime_config
from families.reformer.tests.synthetic import default_raw_config, write_synthetic_checkpoint
from families.reformer.weights import check_state_metadata, expected_shapes, load_weights
from tensorrt_model_connect import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter


def test_parse_config_honors_reformer_defaults_for_omitted_fields():
    minimal = {
        "model_type": "reformer",
        "architectures": ["ReformerModelWithLMHead"],
        "is_decoder": True,
    }
    cfg = parse_config(minimal, None)
    assert cfg.vocab_size == 320
    assert cfg.hidden_size == 256
    assert cfg.num_attention_heads == 12
    assert cfg.attention_head_size == 64
    assert cfg.feed_forward_size == 512
    assert cfg.attn_layers == ("local", "lsh", "local", "lsh", "local", "lsh")
    assert cfg.max_position_embeddings == 4096
    assert cfg.axial_pos_embds is True
    assert cfg.axial_pos_shape == (64, 64)
    assert cfg.axial_pos_embds_dim == (64, 192)
    assert cfg.local_attn_chunk_length == 64
    assert cfg.local_num_chunks_before == 1
    assert cfg.lsh_attn_chunk_length == 64
    assert cfg.lsh_num_chunks_before == 1
    assert cfg.eos_token_ids == (2,)
    assert cfg.max_supported_sequence_length == 64


def test_parse_config_rejects_omitted_or_false_is_decoder():
    raw = {"model_type": "reformer", "architectures": ["ReformerModelWithLMHead"]}
    with pytest.raises(ValueError, match="is_decoder=True"):
        parse_config(raw, None)
    raw["is_decoder"] = False
    with pytest.raises(ValueError, match="is_decoder=True"):
        parse_config(raw, None)


def test_parse_config_generation_config_overrides_eos():
    raw = default_raw_config()
    assert parse_config(raw, None).eos_token_ids == (2,)
    assert parse_config(raw, {}).eos_token_ids == ()
    assert parse_config(raw, {"eos_token_id": None}).eos_token_ids == ()
    assert parse_config(raw, {"eos_token_id": [5, 2, 5]}).eos_token_ids == (5, 2)


@pytest.mark.parametrize(
    ("mutator", "pattern"),
    [
        (lambda c: c.update({"model_type": "gpt2"}), "model_type"),
        (lambda c: c.update({"architectures": ["ReformerForMaskedLM"]}), "architectures"),
        (lambda c: c.update({"tie_word_embeddings": True}), "tie_word_embeddings"),
        (lambda c: c.update({"hidden_act": "gelu"}), "hidden_act"),
        (lambda c: c.update({"hidden_act": None}), "hidden_act"),
        (lambda c: c.update({"local_num_chunks_after": 1}), "local_num_chunks_after=0"),
        (lambda c: c.update({"local_num_chunks_before": 2}), "local_num_chunks_before in"),
        (lambda c: c.update({"lsh_num_chunks_after": 1}), "lsh_num_chunks_after=0"),
        (lambda c: c.update({"attn_layers": []}), "attn_layers"),
        (lambda c: c.update({"attn_layers": ["dense"]}), "attn_layers"),
        (lambda c: c.update({"axial_pos_embds_dim": [8, 8]}), "sum to hidden_size"),
        (lambda c: c.update({"axial_pos_shape": [2, 2]}), "must cover max_position_embeddings"),
        (lambda c: c.update({"axial_pos_shape": [4, 4, 1]}), "2-element"),
        (lambda c: c.update({"hidden_size": True}), "hidden_size"),
        (lambda c: c.update({"hidden_size": None}), "hidden_size"),
        (lambda c: c.update({"hidden_size": 32.0}), "hidden_size"),
        (lambda c: c.update({"layer_norm_eps": 0.0}), "positive, normal float32"),
        (lambda c: c.update({"layer_norm_eps": 1e-45}), "positive, normal float32"),
        (lambda c: c.update({"layer_norm_eps": float("inf")}), "positive, normal float32"),
        (lambda c: c.update({"layer_norm_eps": 10**400}), "positive, normal float32"),
        (lambda c: c.update({"eos_token_id": 258}), "inside the vocabulary"),
        (lambda c: c.update({"eos_token_id": True}), "eos_token_id"),
    ],
)
def test_parse_config_rejects_invalid_fields(mutator, pattern):
    raw = default_raw_config()
    mutator(raw)
    with pytest.raises(ValueError, match=pattern):
        parse_config(raw, None)


def test_parse_json_object_rejects_duplicates_nan_and_surrogates():
    with pytest.raises(ValueError, match="repeats the key"):
        parse_json_object('{"a": 1, "a": 2}', "config.json")
    with pytest.raises(ValueError, match="non-standard JSON"):
        parse_json_object('{"a": NaN}', "config.json")
    with pytest.raises(ValueError, match="lone surrogate"):
        parse_json_object('{"a": "\\ud800"}', "config.json")
    with pytest.raises(ValueError, match="finite double"):
        parse_json_object('{"a": 1e400}', "config.json")


def test_weights_load_and_validate_synthetic_checkpoints(tmp_path: Path):
    for axial in (True, False):
        subdir = tmp_path / f"axial_{axial}"
        write_synthetic_checkpoint(subdir, raw_config=default_raw_config(axial=axial))
        cfg = load_config(subdir)
        weights = load_weights(subdir, cfg)
        assert len(weights.layers) == 3
        assert (weights.axial_pos_0 is not None) == axial
        assert (weights.pos_embeddings is not None) == (not axial)


def test_weights_reject_missing_extra_bad_dtype_bad_shape_and_nan(tmp_path: Path):
    write_synthetic_checkpoint(tmp_path)
    cfg = load_config(tmp_path)
    base_meta = {name: ("torch.float32", shape) for name, shape in expected_shapes(cfg).items()}

    missing_meta = dict(base_meta)
    missing_meta.pop("lm_head.decoder.weight")
    with pytest.raises(ValueError, match="missing tensors"):
        check_state_metadata(missing_meta, cfg)

    extra_meta = dict(base_meta)
    extra_meta["unexpected.weight"] = ("torch.float32", (4,))
    with pytest.raises(ValueError, match="does not use"):
        check_state_metadata(extra_meta, cfg)

    bad_dtype = dict(base_meta)
    bad_dtype["lm_head.decoder.weight"] = ("torch.float16", base_meta["lm_head.decoder.weight"][1])
    with pytest.raises(ValueError, match="must be torch.float32"):
        check_state_metadata(bad_dtype, cfg)

    bad_shape = dict(base_meta)
    bad_shape["lm_head.decoder.weight"] = ("torch.float32", (1, 1))
    with pytest.raises(ValueError, match="must have shape"):
        check_state_metadata(bad_shape, cfg)

    state = torch.load(tmp_path / "pytorch_model.bin", map_location="cpu", weights_only=True)
    state["lm_head.decoder.weight"][0, 0] = float("nan")
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="NaN or infinite"):
        load_weights(tmp_path, cfg)


def test_runtime_config_matches_builder_contract():
    cfg = parse_config(default_raw_config(), {"eos_token_id": 2})
    rc = runtime_config(cfg, 16)
    assert rc == {
        "vocab_size": 258,
        "num_hidden_layers": 3,
        "num_attention_heads": 2,
        "head_dim": 16,
        "max_cache_length": 16,
        "precision": "fp32",
        "eos_token_ids": [2],
    }


@pytest.mark.parametrize(
    ("overrides", "exc_type", "pattern"),
    [
        ({"task": "text_generation"}, ValueError, "supports only task=text_continuation"),
        ({"backend": "trt_rtx"}, ValueError, "supports only the trt backend"),
        ({"precision": "bf16"}, ValueError, "at precision fp16 or fp32"),
        ({"quantization": "nvfp4"}, NotImplementedError, "does not support quantization"),
        ({"quantization": "fp8"}, ValueError, "fp8 requires precision fp16"),
        ({"image_height": 64}, NotImplementedError, "does not support image_height"),
        ({"image_width": 64}, NotImplementedError, "does not support image_width"),
        ({"video_num_frames": 4}, NotImplementedError, "does not support video_num_frames"),
        ({"mtp_seq_len": 2}, NotImplementedError, "does not support mtp_seq_len"),
        ({"graph_transform": lambda g: g}, NotImplementedError, "does not support graph_transform"),
        ({"max_batch_size": 2}, NotImplementedError, "supports only max_batch_size=1"),
        ({"tensor_parallel_size": 2}, NotImplementedError, "tensor or context parallelism"),
        ({"context_parallel_size": 2}, NotImplementedError, "tensor or context parallelism"),
        ({"fp32_layers": (0,)}, NotImplementedError, "per-layer precision overrides"),
        ({"dynamic_kv_cache": True}, NotImplementedError, "does not support dynamic_kv_cache"),
        ({"max_sequence_length": 17}, ValueError, r"max_sequence_length must be in \[1, 16\]"),
    ],
)
def test_build_rejects_unsupported_options(tmp_path: Path, overrides: dict, exc_type, pattern: str):
    ckpt = tmp_path / "ckpt"
    write_synthetic_checkpoint(ckpt)
    kwargs = {
        "model_dir": ckpt,
        "output_path": tmp_path / "out.bundle",
        "family": "reformer",
        "task": "text_continuation",
        "precision": "fp32",
    }
    kwargs.update(overrides)
    request = BuildRequest(**kwargs)
    writer = BundleWriter(tmp_path / "out.bundle")
    with pytest.raises(exc_type, match=pattern):
        build(request, writer)


def test_pure_local_config_caps_at_largest_padded_multiple(tmp_path: Path):
    raw = copy.deepcopy(default_raw_config())
    raw["attn_layers"] = ["local", "local"]
    raw["lsh_attn_chunk_length"] = 4
    raw["local_attn_chunk_length"] = 4
    raw["max_position_embeddings"] = 16
    cfg = parse_config(raw, None)
    assert cfg.has_lsh is False
    assert cfg.max_supported_sequence_length == 16
    assert json.loads(json.dumps(runtime_config(cfg, 16)))["max_cache_length"] == 16

    # When max_position_embeddings is not a multiple of local_attn_chunk_length, ReformerModel pads
    # lengths > 64 to 128 (> 100), so supported length must cap at 64.
    unaligned = copy.deepcopy(default_raw_config(axial=False))
    unaligned["attn_layers"] = ["local", "local"]
    unaligned["local_attn_chunk_length"] = 64
    unaligned["max_position_embeddings"] = 100
    assert parse_config(unaligned, None).max_supported_sequence_length == 64

    ckpt = tmp_path / "unaligned"
    write_synthetic_checkpoint(ckpt, raw_config=unaligned)
    request = BuildRequest(
        model_dir=ckpt,
        output_path=tmp_path / "out.bundle",
        family="reformer",
        task="text_continuation",
        precision="fp32",
        max_sequence_length=70,
    )
    with pytest.raises(ValueError, match=r"max_sequence_length must be in \[1, 64\]"):
        build(request, BundleWriter(tmp_path / "out.bundle"))


def test_non_multiple_local_and_lsh_chunks_cap_sequence_length_at_min_chunk(tmp_path: Path):
    raw = copy.deepcopy(default_raw_config())
    raw["max_position_embeddings"] = 256
    raw["axial_pos_shape"] = [16, 16]
    raw["local_attn_chunk_length"] = 48
    raw["lsh_attn_chunk_length"] = 64
    cfg = parse_config(raw, None)
    assert cfg.max_supported_sequence_length == 48

    ckpt = tmp_path / "ckpt"
    write_synthetic_checkpoint(ckpt, raw_config=raw)
    request = BuildRequest(
        model_dir=ckpt,
        output_path=tmp_path / "out.bundle",
        family="reformer",
        task="text_continuation",
        precision="fp32",
        max_sequence_length=50,
    )
    with pytest.raises(ValueError, match=r"max_sequence_length must be in \[1, 48\]"):
        build(request, BundleWriter(tmp_path / "out.bundle"))
