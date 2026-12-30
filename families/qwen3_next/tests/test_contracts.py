# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family identity, command, and checkpoint-integrity contracts."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import pytest
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.qwen3_next.support import describe
from families.qwen3_next import checkpoint_files
from families.qwen3_next.weights import Weights


def test_exact_family_ownership():
    metadata = ModelMetadata(
        config={"model_type": "qwen3_next", "architectures": ["Qwen3NextForCausalLM"]},
        model_index={},
    )
    family, support = resolve_family(metadata)
    assert family == "qwen3_next"
    assert support.tasks == ("text_generation",)
    assert support.default_task == "text_generation"
    assert support.default_precision == "bf16"
    assert describe(ModelMetadata(config={"model_type": "qwen3_moe"}, model_index={})) is None


def test_cli_routes_bf16_checkpoint(monkeypatch, tmp_path):
    from families.qwen3_next import cli

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_next"}))
    calls = []
    monkeypatch.setattr(
        cli, "build_bundle", lambda request, output: calls.append((request, output))
    )
    assert (
        cli.build(model=str(tmp_path), output=tmp_path / "out.bundle", max_sequence_length=600) == 0
    )
    assert len(calls) == 1
    assert calls[0][0].precision == "bf16"
    assert calls[0][0].max_sequence_length == 600
    assert calls[0][1] == tmp_path / "out.bundle"


def make_checkpoint(root, offsets=(0, 4), payload=b"\x80\x3f\x00\x40"):
    header = json.dumps(
        {"x": {"dtype": "BF16", "shape": [2], "data_offsets": list(offsets)}}
    ).encode()
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "part.safetensors"}})
    )
    (root / "part.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return Weights(root)


def test_weight_ranges_and_complete_mapping(tmp_path):
    weights = make_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="unmapped"):
        weights.finish()
    with weights.view("x") as view:
        assert bytes(view) == b"\x80\x3f\x00\x40"
    weights.finish()
    with (tmp_path / "copy").open("wb") as stream:
        weights.copy("x", stream)
    assert (tmp_path / "copy").read_bytes() == b"\x80\x3f\x00\x40"


@pytest.mark.parametrize("path_kind", ["absolute", "traversal", "link"])
def test_index_rejects_shards_outside_selected_checkpoint(tmp_path, path_kind):
    source = tmp_path / "source"
    source.mkdir()
    make_checkpoint(source)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    outside = source / "part.safetensors"
    if path_kind == "link":
        (checkpoint / outside.name).symlink_to(outside)
    shard = {
        "absolute": str(outside),
        "traversal": "../source/part.safetensors",
        "link": outside.name,
    }[path_kind]
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": shard}})
    )
    weights = Weights(checkpoint)
    with pytest.raises(ValueError, match="Invalid Qwen3-Next checkpoint path|escapes its directory"):
        weights.describe("x")


@pytest.mark.parametrize(
    "name",
    ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
     "generation_config.json", "chat_template.jinja"],
)
def test_checkpoint_rejects_external_metadata_and_bundle_assets(tmp_path, name):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    outside = tmp_path / "unrelated"
    outside.write_bytes(b"outside")
    (checkpoint / name).symlink_to(outside)
    with pytest.raises(ValueError, match="escapes its directory"):
        checkpoint_files.open_checkpoint_file(checkpoint, name)


@pytest.mark.parametrize("asset", ["tokenizer.json", "chat_template.jinja"])
def test_builder_aborts_before_publishing_external_bundle_assets(tmp_path, monkeypatch, asset):
    pytest.importorskip("tensorrt")
    from families.qwen3_next import cli, model

    @dataclass
    class SmallConfig:
        max_position_embeddings: int = 1024
        layer_types: tuple[str, ...] = ("linear_attention",)
        conv_dim: int = 3
        checkpoint_quantization: str | None = None

    monkeypatch.setattr(model.Config, "load", lambda _: SmallConfig())
    monkeypatch.setattr(cli, "select_backend", lambda _: "trt")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    make_checkpoint(checkpoint)
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        if name != asset:
            (checkpoint / name).write_text("{}")
    outside = tmp_path / "external"
    outside.write_text("external data")
    (checkpoint / asset).symlink_to(outside)
    output = tmp_path / "out.bundle"
    with pytest.raises(ValueError, match="escapes its directory"):
        cli.build_bundle(cli.BuildRequest(model_dir=checkpoint), output)
    assert not output.exists()


@pytest.mark.parametrize("shared", [False, True])
def test_hub_checkpoint_links_are_accepted(tmp_path, shared):
    repo = tmp_path / "models--Qwen--Qwen3-Coder-Next"
    checkpoint = repo / "snapshots" / ("1" * 40)
    checkpoint.mkdir(parents=True)
    blob = repo / "blobs" / ("a" * 64)
    blob.parent.mkdir()
    if shared:
        store = tmp_path / "blobs"
        payload = store / "bb" / ("b" * 64)
        payload.parent.mkdir(parents=True)
        payload.write_bytes(b"pinned checkpoint")
        blob.symlink_to(os.path.relpath(payload, blob.parent))
        marker = store / ".huggingface-shared-blobs"
        (checkpoint / "tokenizer.json").symlink_to(os.path.relpath(blob, checkpoint))
        with pytest.raises(ValueError, match="escapes its directory"):
            checkpoint_files.open_checkpoint_file(checkpoint, "tokenizer.json")
        marker.write_bytes(b"1\n")
    else:
        blob.write_bytes(b"pinned checkpoint")
        (checkpoint / "tokenizer.json").symlink_to(os.path.relpath(blob, checkpoint))
    with checkpoint_files.open_checkpoint_file(checkpoint, "tokenizer.json") as stream:
        assert stream.read() == b"pinned checkpoint"


def test_open_rejects_a_directory_replaced_after_resolution(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    nested = checkpoint / "nested"
    nested.mkdir(parents=True)
    (nested / "tokenizer.json").write_bytes(b"checkpoint")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "tokenizer.json").write_bytes(b"external")
    open_regular = checkpoint_files._open_regular

    def replace_parent(path: Path):
        nested.rename(checkpoint / "previous")
        nested.symlink_to(outside)
        return open_regular(path)

    monkeypatch.setattr(checkpoint_files, "_open_regular", replace_parent)
    with pytest.raises(OSError):
        checkpoint_files.open_checkpoint_file(checkpoint, "nested/tokenizer.json")


def test_truncated_checkpoint_rejected(tmp_path):
    weights = make_checkpoint(tmp_path, payload=b"\x00\x00")
    with pytest.raises(ValueError, match="truncated"):
        weights.describe("x")


@pytest.mark.parametrize("offsets", [(-4, 0), (4, 0), (False, 4), (0.0, 4)])
def test_invalid_checkpoint_offsets_rejected(tmp_path, offsets):
    weights = make_checkpoint(tmp_path, offsets=offsets)
    with pytest.raises(ValueError, match="safetensors offsets"):
        weights.describe("x")


@pytest.mark.parametrize(
    "values", [{"precision": "fp16"}, {"tensor_parallel_size": 2}, {"max_sequence_length": 0}]
)
def test_unsupported_build_requests(tmp_path, values):
    from families.qwen3_next.cli import BuildRequest

    with pytest.raises(ValueError):
        BuildRequest(model_dir=tmp_path, **values)
