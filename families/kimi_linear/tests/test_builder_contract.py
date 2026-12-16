# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint admission failures must precede weight loading and compilation."""

import base64
import json

import pytest

from families.kimi_linear.model import _shard_path
from families.kimi_linear.tokenizer import export_tokenizer


@pytest.mark.parametrize(
    "name", ["../outside.safetensors", "/tmp/outside.safetensors", "a/../b", "a\\b"]
)
def test_index_cannot_escape_snapshot(tmp_path, name):
    with pytest.raises(ValueError, match="shard"):
        _shard_path(tmp_path, name)


def test_shard_links_are_limited_to_snapshot_or_hub_cache(tmp_path):
    snapshot = tmp_path / "models--example--checkpoint" / "snapshots" / ("a" * 40)
    blobs = snapshot.parent.parent / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    backing = blobs / "weights"
    backing.write_bytes(b"weights")
    shard = snapshot / "model.safetensors"
    shard.symlink_to(backing)
    assert _shard_path(snapshot, shard.name) == shard
    outside = tmp_path / "unrelated.safetensors"
    outside.write_bytes(b"unrelated")
    shard.unlink()
    shard.symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        _shard_path(snapshot, shard.name)


def test_truncated_rank_file_is_rejected_before_token_export(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"vocab_size": 260}))
    (tmp_path / "tiktoken.model").write_text(base64.b64encode(b"a").decode() + " 0\n")
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "added_tokens_decoder": {str(i): {} for i in range(2, 260)},
            }
        )
    )
    # Contiguous ranks alone cannot establish coverage of the model's logits.
    with pytest.raises(ValueError, match="ID range"):
        export_tokenizer(tmp_path)


def test_symlinked_cache_blobs_cannot_expand_snapshot_scope(tmp_path):
    snapshot = tmp_path / "models--example--checkpoint" / "snapshots" / ("b" * 40)
    snapshot.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    weight = outside / "weight.safetensors"
    weight.write_bytes(b"weights")
    (snapshot.parent.parent / "blobs").symlink_to(outside, target_is_directory=True)
    shard = snapshot / "model.safetensors"
    shard.symlink_to(weight)
    with pytest.raises(ValueError, match="outside"):
        _shard_path(snapshot, shard.name)


def _fixture(directory):
    cfg = dict(
        model_type="kimi_linear",
        hidden_act="silu",
        mla_use_nope=True,
        q_lora_rank=None,
        num_shared_experts=1,
        num_expert_group=1,
        topk_group=1,
        moe_router_activation_func="sigmoid",
        moe_renormalize=True,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        num_nextn_predict_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        rope_scaling=None,
        num_hidden_layers=1,
        model_max_length=128,
        vocab_size=514,
        eos_token_id=257,
        hidden_size=4,
        qk_nope_head_dim=2,
        qk_rope_head_dim=2,
        v_head_dim=4,
        linear_attn_config=dict(
            num_heads=1, full_attn_layers=[1], kda_layers=[], short_conv_kernel_size=4, head_dim=4
        ),
    )
    (directory / "config.json").write_text(json.dumps(cfg))
    pieces = [base64.b64encode(bytes([i])).decode() + f" {i}" for i in range(256)]
    (directory / "tiktoken.model").write_text("\n".join(pieces) + "\n")
    tokenizer = dict(
        bos_token="<s>",
        eos_token="</s>",
        pad_token="</s>",
        unk_token="<unk>",
        additional_special_tokens=["<s>", "</s>"],
        added_tokens_decoder={
            "256": {"content": "<s>"},
            "257": {"content": "</s>"},
            "513": {"content": "<|reserved_token_513|>"},
        },
    )
    (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer))
    return cfg, tokenizer, pieces


def test_byte_vocabulary_requires_every_singleton(tmp_path):
    _, _, pieces = _fixture(tmp_path)
    pieces[97] = base64.b64encode(b"zz").decode() + " 97"
    (tmp_path / "tiktoken.model").write_text("\n".join(pieces) + "\n")
    with pytest.raises(ValueError, match="singleton"):
        export_tokenizer(tmp_path)


def test_added_token_spellings_are_unique(tmp_path):
    _, tokenizer, _ = _fixture(tmp_path)
    assert len(export_tokenizer(tmp_path)["added_tokens"]) == 258
    tokenizer["added_tokens_decoder"]["257"]["content"] = "<s>"
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer))
    with pytest.raises(ValueError, match="spellings"):
        export_tokenizer(tmp_path)


def _request(directory):
    from tensorrt_model_connect import BuildRequest

    return BuildRequest(
        model_dir=directory,
        output_path=directory / "unused.bundle",
        family="kimi_linear",
        task="text_continuation",
        precision="fp16",
        max_sequence_length=128,
    )


def test_build_rejects_tokenizer_before_weights_or_graph(tmp_path, monkeypatch):
    from families.kimi_linear import model

    _, _, pieces = _fixture(tmp_path)
    (tmp_path / "tiktoken.model").write_text("\n".join(pieces[:-1]) + "\n")

    def forbidden(*args, **kwargs):
        raise AssertionError("Weights and graphs must follow tokenizer admission")

    monkeypatch.setattr(model, "Weights", forbidden)
    monkeypatch.setattr(model, "Graph", forbidden)
    with pytest.raises(ValueError, match="ID range"):
        model.build(_request(tmp_path), None)


def test_build_rejects_runtime_invalid_metadata(tmp_path, monkeypatch):
    from families.kimi_linear import model

    cfg, _, _ = _fixture(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("Weights must follow metadata admission")

    monkeypatch.setattr(model, "Weights", forbidden)
    for eos, kernel, message in [(514, 4, "EOS ID"), (257, 17, "convolution kernel")]:
        cfg["eos_token_id"] = eos
        cfg["linear_attn_config"]["short_conv_kernel_size"] = kernel
        (tmp_path / "config.json").write_text(json.dumps(cfg))
        with pytest.raises(ValueError, match=message):
            model.build(_request(tmp_path), None)


def test_head_shape_is_checked_before_graph_compilation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from families.kimi_linear import model

    _fixture(tmp_path)
    monkeypatch.setattr(model, "Weights", lambda *args: SimpleNamespace(shape=lambda _: (259, 4)))

    def forbidden(*args, **kwargs):
        raise AssertionError("Graphs must follow head shape admission")

    monkeypatch.setattr(model, "Graph", forbidden)
    writer = SimpleNamespace(set_header=lambda **kw: None, add_json=lambda *args: None)
    with pytest.raises(ValueError, match="lm_head.weight"):
        model.build(_request(tmp_path), writer)


def test_embedding_shape_is_checked_before_graph_compilation(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from families.kimi_linear import model

    _fixture(tmp_path)
    monkeypatch.setattr(
        model,
        "Weights",
        lambda *args: SimpleNamespace(
            shape=lambda name: (514, 4) if name == "lm_head.weight" else (514, 5)
        ),
    )
    monkeypatch.setattr(
        model, "Graph", lambda *args: pytest.fail("Invalid embedding reached compilation")
    )
    writer = SimpleNamespace(set_header=lambda **kw: None, add_json=lambda *args: None)
    with pytest.raises(ValueError, match="embedding"):
        model.build(_request(tmp_path), writer)


def test_unused_attention_geometry_still_matches_runtime_contract(tmp_path):
    from families.kimi_linear import model

    cfg, _, _ = _fixture(tmp_path)
    cfg["linear_attn_config"]["head_dim"] = 257
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="head_dim"):
        model.build(_request(tmp_path), None)


def test_added_token_keys_cannot_change_during_export(tmp_path):
    _, tokenizer, _ = _fixture(tmp_path)
    tokenizer["added_tokens_decoder"]["0256"] = tokenizer["added_tokens_decoder"].pop("256")
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer))
    with pytest.raises(ValueError, match="canonical"):
        export_tokenizer(tmp_path)
