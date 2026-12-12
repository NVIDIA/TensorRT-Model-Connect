# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from families.personaplex.support import describe
from tensorrt_model_connect.model_support import ModelMetadata, resolve_family


def test_official_identity_resolves_to_the_response_task():
    metadata = ModelMetadata(config={"model_type": "personaplex"}, model_index={})
    family, support = resolve_family(metadata)
    assert family == "personaplex"
    assert describe(metadata) == support
    assert support.default_task == "speech_to_speech_response"
