# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from families.mra.checkpoint import read_config


CONFIG = {
    "model_type": "mra",
    "architectures": ["MraForMaskedLM"],
    "torch_dtype": "float32",
    "approx_mode": "full",
    "block_per_row": 4,
    "initial_prior_diagonal_n_blocks": 0,
    "initial_prior_first_n_blocks": 0,
    "position_embedding_type": "absolute",
    "hidden_act": "gelu",
    "hidden_size": 768,
    "intermediate_size": 3072,
    "layer_norm_eps": 1e-5,
    "max_position_embeddings": 512,
    "num_attention_heads": 12,
    "num_hidden_layers": 12,
    "type_vocab_size": 1,
    "vocab_size": 50265,
    "bos_token_id": 0,
    "pad_token_id": 1,
    "eos_token_id": 2,
}


def _write_config(directory, values):
    (directory / "config.json").write_text(json.dumps(values), encoding="utf-8")


def test_pinned_topology(tmp_path):
    _write_config(tmp_path, CONFIG)
    assert read_config(tmp_path) == pytest.approx(1e-5)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("block_per_row", 4.0),
        ("initial_prior_first_n_blocks", False),
        ("max_position_embeddings", 513),
        ("approx_mode", "sparse"),
        ("approx_mode", None),
        ("add_cross_attention", True),
        ("layer_norm_eps", float("nan")),
        ("layer_norm_eps", 0.0),
        ("layer_norm_eps", 1e-100),
        ("layer_norm_eps", 1e100),
    ],
)
def test_rejects_unimplemented_or_invalid_config(tmp_path, key, value):
    _write_config(tmp_path, CONFIG | {key: value})
    with pytest.raises(ValueError, match=key):
        read_config(tmp_path)


def test_reference_mask_round_trips_through_mra_integer_conversion():
    torch = pytest.importorskip("torch")
    from .reference import _mra_extended_mask

    original = torch.tensor([[1, 0, 1, 0]])
    mask = _mra_extended_mask(original, original.shape)
    round_trip = (1.0 + mask / 10000.0).to(torch.int32).reshape_as(original)
    assert torch.equal(round_trip, original)
    generic_mask = (1 - original.to(torch.float32)) * torch.finfo(torch.float32).min
    assert not torch.equal((1.0 + generic_mask / 10000.0).to(torch.int32), original)


def test_reference_config_defaults(tmp_path):
    _write_config(tmp_path, {"model_type": "mra", "architectures": ["MraForMaskedLM"]})
    assert read_config(tmp_path) == pytest.approx(1e-5)


@pytest.mark.parametrize(
    ("changed", "values", "dtype", "message"),
    [
        ("mra.embeddings.word_embeddings.weight", [1], "int32", "Expected float32"),
        ("mra.embeddings.word_embeddings.weight", [[1]], "float32", "Expected float32"),
        ("mra.embeddings.word_embeddings.weight", [float("inf")], "float32", "Nonfinite"),
        ("cls.predictions.decoder.weight", [2], "float32", "tied to the word embeddings"),
        ("cls.predictions.decoder.bias", [2], "float32", "bias aliases disagree"),
        ("mra.embeddings.position_ids", [[0]], "int64", "position ids do not match"),
        ("mra.embeddings.position_ids", [[0, *range(3, 514)]], "int64", "position ids do not match"),
    ],
)
def test_invalid_weight_state_is_rejected(tmp_path, monkeypatch, changed, values, dtype, message):
    torch = pytest.importorskip("torch")
    from families.mra import checkpoint

    names = (
        "mra.embeddings.word_embeddings.weight",
        "cls.predictions.decoder.weight",
        "cls.predictions.bias",
        "cls.predictions.decoder.bias",
    )
    state = {name: torch.tensor([1.0]) for name in names}
    state["mra.embeddings.position_ids"] = torch.arange(2, 514).reshape(1, 512)
    state[changed] = torch.tensor(values, dtype=getattr(torch, dtype))

    def load(path, *, map_location, weights_only):
        assert path == tmp_path / "pytorch_model.bin"
        assert map_location == "cpu" and weights_only
        return state

    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(checkpoint, "_parameters", lambda: iter((name, (1,)) for name in names))
    with pytest.raises(ValueError, match=message):
        checkpoint.read_weights(tmp_path)


def test_cpu_sparse_operators_preserve_pair_orientation_and_reduction():
    torch = pytest.importorskip("torch")
    from .reference import _CpuOperators

    query = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])
    key = torch.tensor([[[[5.0, 7.0]], [[11.0, 13.0]]]])
    values = torch.tensor([[[[17.0, 19.0]], [[23.0, 29.0]]]])
    # Two distinct key blocks go to query zero; query block one is unsampled.
    indices = torch.tensor([[0, 1]])
    scores = _CpuOperators.mm_to_sparse(query, key, indices)
    expected = torch.tensor([[[[5.0, 10.0], [7.0, 14.0]], [[11.0, 22.0], [13.0, 26.0]]]])
    torch.testing.assert_close(scores, expected)
    maxima, gathered = _CpuOperators.index_max(scores.amax(dim=2).transpose(1, 2), indices, 2, 2)
    torch.testing.assert_close(maxima, torch.tensor([[13.0, 26.0, -1e8, -1e8]]))
    torch.testing.assert_close(gathered, torch.tensor([[[13.0, 13.0], [26.0, 26.0]]]))
    dense = _CpuOperators.sparse_dense_mm(scores, indices, values, 2)
    torch.testing.assert_close(dense, torch.tensor([[[[848.0, 1696.0]], [[0.0, 0.0]]]]))


def test_staged_tokenizer_works_without_a_hub_cache(tmp_path, monkeypatch):
    from huggingface_hub import constants
    from families.mra.model import tokenizer_path
    from .test_e2e import _stage_tokenizer

    staged = tmp_path / "external"
    staged.mkdir()
    path = staged / "roberta-base-tokenizer.json"
    path.write_bytes(b"tokenizer data")
    cache = tmp_path / "hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    _stage_tokenizer(staged, cache)
    assert tokenizer_path().read_bytes() == path.read_bytes()
