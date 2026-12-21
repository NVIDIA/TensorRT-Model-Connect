# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint layout and topology supported by the MRA Base 512-4 family."""

import json
from pathlib import Path

import numpy as np

SEQUENCE = 512
WIDTH = 768
HEADS = 12
INTERMEDIATE = 3072
LAYERS = 12
VOCABULARY = 50265
BLOCK_SIZE = 32
SELECTED_BLOCKS = (SEQUENCE // BLOCK_SIZE) * 4
CHECKPOINT = "uw-madison/mra-base-512-4"
REVISION = "48d9b4b087bff439ab901301ca3325799b8d8423"
TOKENIZER = "FacebookAI/roberta-base"
TOKENIZER_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"

_TOPOLOGY = {
    "model_type": "mra",
    "architectures": ["MraForMaskedLM"],
    "approx_mode": "full",
    "block_per_row": 4,
    "initial_prior_diagonal_n_blocks": 0,
    "initial_prior_first_n_blocks": 0,
    "position_embedding_type": "absolute",
    "add_cross_attention": False,
    "tie_word_embeddings": True,
    "hidden_act": "gelu",
    "hidden_size": WIDTH,
    "intermediate_size": INTERMEDIATE,
    "max_position_embeddings": SEQUENCE,
    "num_attention_heads": HEADS,
    "num_hidden_layers": LAYERS,
    "type_vocab_size": 1,
    "vocab_size": VOCABULARY,
    "bos_token_id": 0,
    "pad_token_id": 1,
    "eos_token_id": 2,
}


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate config key: {key}")
        result[key] = value
    return result


def read_config(model_dir: Path) -> float:
    config = json.loads(
        (model_dir / "config.json").read_text(encoding="utf-8"),
        object_pairs_hook=_json_object,
    )
    if not isinstance(config, dict):
        raise ValueError("MRA config must be an object")
    for key, expected in _TOPOLOGY.items():
        # The pinned Transformers MraConfig defaults to Base 512-4. Require
        # the checkpoint identity explicitly and apply defaults to topology.
        default = None if key in ("model_type", "architectures") else expected
        value = config.get(key, default)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"MRA requires {key}={expected!r}; received {value!r}")
    epsilon = config.get("layer_norm_eps", 1e-5)
    if type(epsilon) not in (float, int) or not float(np.finfo(np.float32).tiny) <= epsilon <= 1:
        raise ValueError("MRA layer_norm_eps must be a normal positive float32 no larger than 1")
    return float(epsilon)


def _parameters():
    yield "mra.embeddings.word_embeddings.weight", (VOCABULARY, WIDTH)
    yield "mra.embeddings.position_embeddings.weight", (SEQUENCE + 2, WIDTH)
    yield "mra.embeddings.token_type_embeddings.weight", (1, WIDTH)
    for suffix in ("weight", "bias"):
        yield f"mra.embeddings.LayerNorm.{suffix}", (WIDTH,)
    for index in range(LAYERS):
        layer = f"mra.encoder.layer.{index}"
        for name, output, inputs in (
            ("attention.self.query", WIDTH, WIDTH),
            ("attention.self.key", WIDTH, WIDTH),
            ("attention.self.value", WIDTH, WIDTH),
            ("attention.output.dense", WIDTH, WIDTH),
            ("intermediate.dense", INTERMEDIATE, WIDTH),
            ("output.dense", WIDTH, INTERMEDIATE),
        ):
            yield f"{layer}.{name}.weight", (output, inputs)
            yield f"{layer}.{name}.bias", (output,)
        for name in ("attention.output.LayerNorm", "output.LayerNorm"):
            for suffix in ("weight", "bias"):
                yield f"{layer}.{name}.{suffix}", (WIDTH,)
    head = "cls.predictions"
    yield f"{head}.transform.dense.weight", (WIDTH, WIDTH)
    yield f"{head}.transform.dense.bias", (WIDTH,)
    for suffix in ("weight", "bias"):
        yield f"{head}.transform.LayerNorm.{suffix}", (WIDTH,)
    yield f"{head}.decoder.weight", (VOCABULARY, WIDTH)
    yield f"{head}.bias", (VOCABULARY,)
    yield f"{head}.decoder.bias", (VOCABULARY,)


def read_weights(model_dir: Path) -> dict[str, np.ndarray]:
    import torch

    if tuple(int(part) for part in torch.__version__.split(".")[:2]) < (2, 6):
        raise RuntimeError("MRA PyTorch checkpoints require torch 2.6 or newer")
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected an MRA state dictionary")
    weights = {}
    for name, shape in _parameters():
        tensor = state.get(name)
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32
                or tuple(tensor.shape) != shape or tensor.layout != torch.strided):
            raise ValueError(f"Expected float32 MRA tensor {name} of shape {shape}")
        array = tensor.detach().contiguous().numpy()
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite MRA tensor {name}")
        weights[name] = array
    if not np.array_equal(weights["cls.predictions.bias"], weights["cls.predictions.decoder.bias"]):
        raise ValueError("MRA decoder bias aliases disagree")
    if not np.array_equal(
        weights["mra.embeddings.word_embeddings.weight"], weights["cls.predictions.decoder.weight"]
    ):
        raise ValueError("MRA decoder weight must be tied to the word embeddings")
    position_ids = state.get("mra.embeddings.position_ids")
    if (not isinstance(position_ids, torch.Tensor) or position_ids.dtype != torch.int64
            or tuple(position_ids.shape) != (1, SEQUENCE)
            or not torch.equal(position_ids[0], torch.arange(2, SEQUENCE + 2))):
        raise ValueError("MRA checkpoint position ids do not match the expected absolute positions")
    return weights
