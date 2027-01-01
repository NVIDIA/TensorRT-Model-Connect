# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.xlstm.tests.tiny import run_plan, write_checkpoint
from tools.variant_coverage import covers_variant


@covers_variant(precision="fp32")
@covers_variant(precision="bf16")
@pytest.mark.gpu
def test_bf16_gemms_follow_the_fp32_graph(tmp_path):
    torch = pytest.importorskip("torch")
    from families.xlstm.network import build_plan

    config = write_checkpoint(tmp_path)
    ids = [0, 5, 17, 99, 3, 64, 64, 8]
    reference = run_plan(build_plan(tmp_path, config, False), config, ids)
    actual = run_plan(build_plan(tmp_path, config, False, precision="bf16"), config, ids)
    assert torch.isfinite(actual).all()
    error = (actual - reference).abs().max() / reference.abs().max()
    assert 0 < error < 0.05, error
    assert (actual.argmax(-1) == reference.argmax(-1)).float().mean() >= 0.75
