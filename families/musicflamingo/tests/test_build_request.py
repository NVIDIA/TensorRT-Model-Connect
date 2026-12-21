# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from families.musicflamingo.cli import BuildRequest, coerce_request
from tensorrt_model_connect import BuildRequest as SharedRequest


def test_shared_request_keeps_family_dimensions(tmp_path):
    request = SharedRequest(tmp_path, tmp_path / "out", "musicflamingo", "audio_text_to_text", "bf16",
                            max_sequence_length=1024, verbose=True)
    assert coerce_request(request) == BuildRequest(tmp_path, 1024, True)


def test_shared_request_rejects_unsupported_dimensions(tmp_path):
    request = SharedRequest(tmp_path, tmp_path / "out", "musicflamingo", "audio_text_to_text", "bf16",
                            context_parallel_size=2)
    with pytest.raises(NotImplementedError, match="context_parallel_size"):
        coerce_request(request)


@pytest.mark.parametrize("capacity", [True, 4.0, 0])
def test_cli_request_rejects_nonpositive_or_noninteger_capacity(tmp_path, capacity):
    with pytest.raises(ValueError, match="max_sequence_length"):
        BuildRequest(tmp_path, capacity)
