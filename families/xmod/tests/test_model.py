# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from tensorrt_model_connect import BuildRequest
from families.xmod.model import build, geometry, load_weights
from tools.variant_coverage import covers_variant


def test_english_adapter_geometry():
    from transformers import XmodConfig

    config = XmodConfig(languages=["de_DE", "en_XX"], pre_norm=False, adapter_layer_norm=False,
                        adapter_reuse_layer_norm=True, ln_before_adapter=True).to_dict()
    assert geometry(config) == (12, 64)
    with pytest.raises(ValueError, match="English"):
        geometry({**config, "languages": ["de_DE"]})
    with pytest.raises(NotImplementedError, match="post normalization"):
        geometry({**config, "pre_norm": True})


def test_checkpoint_requires_the_selected_adapter(tmp_path):
    import torch
    from transformers import XmodConfig, XmodModel

    config = XmodConfig(hidden_size=16, num_attention_heads=2, num_hidden_layers=1,
        intermediate_size=32, max_position_embeddings=16, vocab_size=64, languages=["de_DE", "en_XX"],
        pre_norm=False, adapter_layer_norm=False, adapter_reuse_layer_norm=True, ln_before_adapter=True)
    state = {"roberta." + key: tensor for key, tensor in XmodModel(config, add_pooling_layer=False).state_dict().items()}
    del state["roberta.encoder.layer.0.output.adapter_modules.en_XX.dense1.weight"]
    torch.save(state, tmp_path / "pytorch_model.bin")
    with pytest.raises(ValueError, match="adapter_modules.en_XX.dense1.weight"):
        load_weights(tmp_path, config.to_dict())


@pytest.mark.gpu
@covers_variant(precision="fp16")
@covers_variant(precision="fp32")
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_tiny_encoder_matches_upstream(precision):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from families.xmod.tests.encoder_check import check_encoder

    check_encoder(precision)


def test_unsupported_profiles_fail_before_weights(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "xmod", "encoding", "fp32")
    for update in ({"precision": "bf16"}, {"task": "embedding"}, {"tensor_parallel_size": 2},
                   {"max_batch_size": 2}, {"dynamic_kv_cache": True}, {"quantization": "fp8"}):
        with pytest.raises((ValueError, NotImplementedError)):
            build(replace(request, **update), None)
