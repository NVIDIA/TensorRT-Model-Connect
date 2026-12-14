# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import unittest
from unittest.mock import patch

import pytest

from families.nanochat.checkpoint import (
    SPECIAL_TOKENS,
    Config,
    load_weights,
    parse_tokenizer,
    tensor_shapes,
)


class CheckpointContract(unittest.TestCase):
    def test_checkpoint_config_rejects_float_sequence_length(self):
        config = {
            "sequence_len": 1024,
            "vocab_size": 32768,
            "n_layer": 22,
            "n_head": 22,
            "n_kv_head": 22,
            "n_embd": 1408,
            "bos_token_id": 32759,
            "eos_token_id": 32759,
            "pad_token_id": 32759,
            "model_type": "nanochat",
            "architectures": ["NanoChatForCausalLM"],
            "window_pattern": "L",
            "torch_dtype": "bfloat16",
        }
        self.assertEqual(Config.from_json(json.dumps(config)).length, 1024)
        config["sequence_len"] = 1024.0
        with self.assertRaisesRegex(ValueError, "sequence_len"):
            Config.from_json(json.dumps(config))

    def test_tokenizer_does_not_invoke_unexpected_pickle_globals(self):
        data = pickle.dumps(str, protocol=4)
        with patch("pickle.loads") as loads, patch("pickle.load") as load:
            with self.assertRaisesRegex(ValueError, "unexpected tokenizer opcode STACK_GLOBAL"):
                parse_tokenizer(data)
            loads.assert_not_called()
            load.assert_not_called()


def test_rejects_bad_tokenizer_pattern():
    ranks = {i.to_bytes(1 if i < 256 else 2, "big"): i for i in range(32759)}
    state = {
        "name": "rustbpe",
        "pat_str": "[",
        "mergeable_ranks": ranks,
        "special_tokens": {token: 32759 + i for i, token in enumerate(SPECIAL_TOKENS)},
    }
    with patch("families.nanochat.checkpoint._tokenizer_state", return_value=state):
        with pytest.raises(ValueError, match="split pattern"):
            parse_tokenizer(b"")


@pytest.fixture
def tiny_checkpoint():
    import torch

    config = Config(2, 32, 1, 1, 4, 31)
    return torch, config, {name: torch.ones(shape) for name, shape in tensor_shapes(config).items()}


@pytest.mark.parametrize("name", ["lm_head.weight", "resid_lambdas"])
def test_rejects_finite_values_that_overflow_bf16(tmp_path, tiny_checkpoint, name):
    torch, config, values = tiny_checkpoint
    values[name].fill_(torch.finfo(torch.float32).max)
    path = tmp_path / "weights.bin"
    torch.save(values, path)
    with pytest.raises(ValueError, match="non-finite BF16"):
        load_weights(path, config)


@pytest.mark.parametrize("name", ["resid_lambdas", "x0_lambdas", "smear_lambda", "backout_lambda"])
def test_rounds_coefficients_for_bf16_activations(tmp_path, tiny_checkpoint, name):
    torch, config, values = tiny_checkpoint
    values[name].fill_(1 + 3 / 1024)
    path = tmp_path / "weights.bin"
    torch.save(values, path)
    coefficient = load_weights(path, config)[name].item()
    assert (
        torch.tensor(1.75, dtype=torch.bfloat16).float() * coefficient
    ).bfloat16().item() == 1.75
