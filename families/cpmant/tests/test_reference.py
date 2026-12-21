# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from families.cpmant.checkpoint import Config
from families.cpmant.positions import relative_buckets
from families.cpmant.tests.test_checkpoint import CONFIG


def test_all_relative_bucket_boundaries_against_transformers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import CpmAntConfig
    from transformers.models.cpmant.modeling_cpmant import CpmAntSegmentPositionEmbedding

    metadata = {**CONFIG, "position_bias_num_buckets": 512, "position_bias_max_distance": 2048}
    config = Config.from_dict(metadata)
    reference = CpmAntSegmentPositionEmbedding(CpmAntConfig(**metadata))
    offsets = torch.arange(-2047, 2048, dtype=torch.int32)
    buckets = reference._position_bucket(offsets, 512, 2048)
    np.testing.assert_array_equal(relative_buckets(config, 2048), buckets.numpy())


def test_transformers_loads_legacy_index_and_cached_steps(tmp_path):
    torch = pytest.importorskip("torch", minversion="2.6")
    pytest.importorskip("transformers")
    from transformers import CpmAntConfig, CpmAntModel

    from families.cpmant.tests.test_e2e import _load_reference

    (tmp_path / "config.json").write_text(json.dumps(CONFIG), encoding="utf-8")
    torch.manual_seed(723)
    original = CpmAntModel(CpmAntConfig(**CONFIG)).eval()
    state = original.state_dict()
    head = torch.randn((CONFIG["vocab_size"], CONFIG["hidden_size"]))
    shard = "pytorch_model-00001-of-00001.bin"
    torch.save(dict(state, **{"lm_head.weight": head}), tmp_path / shard)
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": sum(t.nbytes for t in state.values())},
                "weight_map": dict.fromkeys(state, shard),
            }
        ),
        encoding="utf-8",
    )
    model, loaded_head = _load_reference(tmp_path)
    torch.testing.assert_close(loaded_head, head, atol=0, rtol=0)
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, state[name], atol=0, rtol=0)
    prefix = torch.tensor([[6, 4, 10]])
    with torch.inference_mode():
        prefill = model(prefix, use_cache=True)
        decode = model(
            torch.tensor([[6, 4, 10, 8]]), use_cache=True, past_key_values=prefill.past_key_values
        )
    assert decode.last_hidden_state.shape == (1, 1, CONFIG["hidden_size"])
    assert decode.past_key_values.get_seq_length() == 7
    assert torch.isfinite(decode.last_hidden_state).all()
