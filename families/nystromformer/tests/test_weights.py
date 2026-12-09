# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.nystromformer.model import _load_weights


def test_rejects_inconsistent_tied_decoder_bias(tmp_path):
    import torch

    torch.save(
        {
            "cls.predictions.bias": torch.zeros(3),
            "cls.predictions.decoder.bias": torch.ones(3),
        },
        tmp_path / "pytorch_model.bin",
    )
    with pytest.raises(ValueError, match=r"untied cls\.predictions\.decoder\.bias"):
        _load_weights(tmp_path)


def test_rejects_integer_weights(tmp_path):
    import torch

    torch.save(
        {"nystromformer.embeddings.LayerNorm.weight": torch.ones(3, dtype=torch.int32)},
        tmp_path / "pytorch_model.bin",
    )
    with pytest.raises(ValueError, match="is not floating point"):
        _load_weights(tmp_path)
