# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family
from families.nemotron_embed.support import describe


def test_bidirectional_embed_checkpoint_has_one_owner():
    metadata = ModelMetadata(
        {
            "model_type": "mistral3",
            "pooling": "avg",
            "text_config": {"model_type": "ministral3", "is_causal": False},
        },
        {},
    )
    family, support = resolve_family(metadata)
    assert family == "nemotron_embed"
    assert support.tasks == ("text_to_embedding",)
    assert support.default_task == "text_to_embedding"
    assert support.default_precision == "bf16"


def test_generative_ministral_is_not_claimed():
    assert (
        describe(
            ModelMetadata(
                {
                    "model_type": "mistral3",
                    "pooling": "avg",
                    "text_config": {"model_type": "ministral3", "is_causal": True},
                },
                {},
            )
        )
        is None
    )


def test_build_accepts_only_fp32_and_bf16():
    from types import SimpleNamespace

    import pytest

    from families.nemotron_embed.model import build

    request = SimpleNamespace(
        task="text_to_embedding",
        backend="trt",
        dynamic_kv_cache=False,
        precision="fp16",
        tensor_parallel_size=1,
        context_parallel_size=1,
        max_batch_size=1,
        quantization=None,
        fp32_layers=(),
        image_height=None,
        image_width=None,
        video_num_frames=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
    )
    with pytest.raises(NotImplementedError, match="fp32 or bf16"):
        build(request, None)
