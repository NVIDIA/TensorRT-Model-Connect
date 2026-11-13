# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent small hybrid model checks recurrence and partial rotary across chunk boundaries."""

import json
import os
import subprocess

import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest, build
from .test_e2e import _selected


def test_hybrid_recurrence_semantics(pytestconfig, tmp_path):
    if not _selected(pytestconfig):
        pytest.skip("select bamba to run native recurrence validation")
    import torch
    from safetensors.torch import save_file
    from transformers import BambaConfig, BambaModel

    torch.set_num_threads(4)
    with torch.random.fork_rng():
        torch.manual_seed(485)
        cfg = BambaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=32,
            max_position_embeddings=256,
            attn_rotary_emb=8,
            attn_layer_indices=[1],
            mamba_d_state=4,
            mamba_d_conv=4,
            mamba_d_head=16,
            mamba_n_heads=8,
            mamba_n_groups=1,
            mamba_expand=2,
            mamba_chunk_size=8,
            rms_norm_eps=1e-5,
        )
        cfg._attn_implementation = "eager"
        reference = BambaModel(cfg).eval()
        assert reference.rotary_emb.inv_freq.numel() == 4
    # This fixture is a semantic regression, not checkpoint qualification.
    model_dir = tmp_path / "checkpoint"
    model_dir.mkdir()
    raw = cfg.to_dict()
    raw["architectures"] = ["BambaForCausalLM"]
    raw.pop("rope_parameters", None)
    (model_dir / "config.json").write_text(json.dumps(raw))
    state = {"model." + k: v.contiguous() for k, v in reference.state_dict().items()}
    save_file(state, str(model_dir / "model.safetensors"))
    (model_dir / "model.safetensors.index.json").write_text(
        json.dumps(dict(weight_map={k: "model.safetensors" for k in state}))
    )
    bundle = tmp_path / "tiny.bundle"
    build(
        BuildRequest(
            model_dir, bundle, "bamba", "text_to_token_features", "fp32", max_sequence_length=64
        )
    )
    for length in (1, 3, 7, 8, 9, 17, 64):
        ids = [(i * 7 + 2) % 32 for i in range(length)]
        result = subprocess.run(
            [
                os.environ["TRTMC_BINARY"],
                "encode",
                str(bundle),
                "--runtime-root",
                os.environ["TRTMC_RUNTIME_ROOT"],
                "--task",
                "text_to_token_features",
                "--token-ids",
                json.dumps(ids),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        actual = json.loads(result.stdout)
        tokens = torch.tensor([ids])
        with torch.inference_mode():
            expected = reference(
                input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False
            ).last_hidden_state.numpy()[0]
        assert actual["shape"] == list(expected.shape)
        native = np.asarray(actual["values"], np.float32).reshape(expected.shape)
        np.testing.assert_allclose(native, expected, atol=0.001, rtol=0.0001)
