# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from families.xcodec2.model import build
from families.xcodec2.support import PRECISIONS, TASK


def test_build_accepts_fp16_and_fp32_only():
    assert PRECISIONS == ("fp16", "fp32")
    for precision in ("bf16", "fp8"):
        request = SimpleNamespace(task=TASK, backend="trt", precision=precision)
        with pytest.raises(ValueError, match="fp16 or FP32"):
            build(request, None)
