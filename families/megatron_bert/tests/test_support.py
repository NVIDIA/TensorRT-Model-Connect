# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact Megatron-BERT ownership and its supported build Task."""

from tensorrt_model_connect.model_support import ModelMetadata

from families.megatron_bert.support import describe


def test_resolves_megatron_bert_as_encoding():
    """The published checkpoint config selects the encoding family."""
    support = describe(ModelMetadata(config={"model_type": "megatron-bert"}, model_index={}))
    assert support is not None
    assert support.default_task == "encoding"
    assert set(support.tasks) == {"encoding"}


def test_does_not_claim_bert():
    """A standard BERT checkpoint has a different family owner."""
    assert describe(ModelMetadata(config={"model_type": "bert"}, model_index={})) is None
