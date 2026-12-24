# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import json

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.gptj.model import build, geometry, load_weights, rotary_tables


def test_partial_rotary_geometry():
    config = {"model_type": "gptj", "n_embd": 4096, "n_head": 16, "n_layer": 28,
              "n_positions": 2048, "vocab_size": 50400, "rotary_dim": 64}
    assert geometry(config) == (16, 256, 64, 16384)
    for update in ({"n_head": 15}, {"rotary_dim": 257}, {"rotary_dim": 63}, {"n_embd": 0}):
        with pytest.raises(ValueError):
            geometry({**config, **update})


def test_rotary_tables_match_upstream():
    from transformers.models.gptj.modeling_gptj import create_sinusoidal_positions

    sin, cos = np.split(create_sinusoidal_positions(2048, 64).numpy(), 2, axis=-1)
    actual_cos, actual_sin = rotary_tables(2048, 64)
    np.testing.assert_allclose(actual_cos, np.repeat(cos, 2, axis=-1), atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(actual_sin, np.repeat(sin, 2, axis=-1), atol=2e-6, rtol=2e-6)


def test_checkpoint_requires_language_head_bias(tmp_path):
    import torch
    from transformers import GPTJConfig, GPTJForCausalLM

    config = GPTJConfig(n_embd=16, n_head=2, n_layer=1, n_positions=8, rotary_dim=4, vocab_size=32)
    state = GPTJForCausalLM(config).state_dict()
    del state["lm_head.bias"]
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="lm_head.bias"):
        load_weights(tmp_path, config.to_dict())


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "gptj", "text_continuation", "fp32")
    for update in ({"precision": "int8"}, {"task": "encoding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)


def test_reject_wrong_model_type(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    with pytest.raises(ValueError, match="model_type"):
        build(BuildRequest(tmp_path, tmp_path / "out.bundle", "gptj", "text_continuation", "fp32"), None)


@pytest.mark.parametrize("precision", ["fp16", "bf16"])
def test_half_precision_cached_decoder(precision):
    from families.gptj.tests.decoder_check import check_cached_decoder

    check_cached_decoder(precision)
